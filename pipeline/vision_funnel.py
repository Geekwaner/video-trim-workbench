"""Three-stage visual funnel orchestrator:
  Stage 0: 5-frame Early Exit probe (fast-detects always-on shopping carts -> no_content)
  Stage 1: Concurrent Coarse Contact Sheet scan + overlay_watch <1s flash radar windows
  Stage 2: +-1.0s @ 12fps local boundary refinement (with corner ROI zoom & all_hit auto-expand)
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import PipelineConfig
from .logging_hub import emit
from .llm_client import DeepSeekClient, Priority, ValidationExhaustedError
from .models import Finding, SheetMeta
from .preprocess import (
    PreprocessResult,
    extract_early_exit_sheet,
    extract_window_sheets,
)
from .prompt_builder import (
    PromptBuilder,
    sheet_constraints,
    validate_coarse_response,
    validate_early_exit_response,
    validate_refine_response,
)


@dataclass
class _CoarseSpan:
    start_ms: int
    end_ms: int
    prev_clean_ms: int
    next_clean_ms: int
    category: str
    decision: str
    region: str
    evidence: str
    first_frame_id: str


@dataclass
class VisionFunnelResult:
    findings: List[Finding] = field(default_factory=list)
    visual_coverage: str = "complete"
    incomplete_intervals: List[List[int]] = field(default_factory=list)
    early_exit_no_content: bool = False
    stats: Dict[str, Any] = field(default_factory=dict)


def _group_coarse_hits(
    raw_hits: List[Tuple[int, int, str, str, str, str, str]],
    duration_ms: int,
    max_gap_ms: int = 1200,
) -> List[_CoarseSpan]:
    """Group adjacent coarse hits of the same category into contiguous candidate spans.

    Each raw_hit tuple: (cover_start_ms, cover_end_ms, frame_id, category, decision, region, evidence)
    """
    if not raw_hits:
        return []
    ordered = sorted(raw_hits, key=lambda x: (x[0], x[1]))
    spans: List[_CoarseSpan] = []
    for cs, ce, fid, cat, dec, reg, ev in ordered:
        if (
            spans
            and spans[-1].category == cat
            and spans[-1].decision == dec
            and cs <= spans[-1].end_ms + max_gap_ms
        ):
            spans[-1].end_ms = max(spans[-1].end_ms, ce)
            spans[-1].next_clean_ms = min(duration_ms, spans[-1].end_ms + 1000)
        else:
            spans.append(_CoarseSpan(
                start_ms=cs,
                end_ms=ce,
                prev_clean_ms=max(0, cs - 1000),
                next_clean_ms=min(duration_ms, ce + 1000),
                category=cat,
                decision=dec,
                region=reg,
                evidence=ev,
                first_frame_id=fid,
            ))
    return spans


async def _run_early_exit_probe(
    video: str | Path,
    probe_info: Dict[str, Any],
    work_dir: Path,
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
) -> bool:
    """Return True if a commercial overlay is confirmed present across 100% of the video."""
    sheet1 = extract_early_exit_sheet(
        video, probe_info, work_dir, cfg,
        fractions=(0.10, 0.30, 0.50, 0.70, 0.90),
        prefix="early_exit_p1",
    )
    if sheet1 is None or len(sheet1.cells) < 5:
        return False

    msgs1 = prompt_builder.build_early_exit_messages(sheet1)
    try:
        res1 = await llm_client.call_json_with_validation(
            msgs1,
            lambda d: validate_early_exit_response(d, sheet1),
            priority=Priority.EARLY_EXIT,
            cache_tag=f"early_exit_p1:{sheet1.sheet_id}",
        )
    except Exception:
        return False

    hit_cells1 = res1.get("hit_cells") or []
    if len(hit_cells1) < len(sheet1.cells) or not res1.get("same_fixed_region"):
        return False

    # Secondary 6-frame confirmation probe before triggering no_content
    sheet2 = extract_early_exit_sheet(
        video, probe_info, work_dir, cfg,
        fractions=(0.05, 0.20, 0.40, 0.60, 0.80, 0.95),
        prefix="early_exit_p2",
    )
    if sheet2 is None or len(sheet2.cells) < 6:
        return False
    msgs2 = prompt_builder.build_early_exit_messages(sheet2)
    try:
        res2 = await llm_client.call_json_with_validation(
            msgs2,
            lambda d: validate_early_exit_response(d, sheet2),
            priority=Priority.EARLY_EXIT,
            cache_tag=f"early_exit_p2:{sheet2.sheet_id}",
        )
    except Exception:
        return False

    hit_cells2 = res2.get("hit_cells") or []
    return len(hit_cells2) >= len(sheet2.cells) and bool(res2.get("same_fixed_region"))


async def _refine_single_edge(
    video: str | Path,
    probe_info: Dict[str, Any],
    span: _CoarseSpan,
    edge_type: str,
    span_idx: int,
    work_dir: Path,
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
) -> Tuple[int, str, bool]:
    """Refine either start_edge or end_edge at 12fps; auto-expands outward if all_hit=True.

    Returns (refined_ms, decision, complete_ok).
    """
    duration_ms = int(probe_info.get("source_duration_ms") or 0)
    pad = cfg.refine_window_pad_ms
    roi = span.region if span.region in ("top_left", "top_right", "bottom_left", "bottom_right") else None

    if edge_type == "start_edge":
        win_s = max(0, span.start_ms - pad)
        win_e = min(duration_ms, span.start_ms + 300)
        fallback_ms = span.start_ms
    else:
        win_s = max(0, span.end_ms - 300)
        win_e = min(duration_ms, span.end_ms + pad)
        fallback_ms = span.end_ms

    decision = span.decision
    for expand in range(cfg.refine_max_expands + 1):
        prefix = f"refine_s{span_idx:02d}_{edge_type}_e{expand}"
        sheets = extract_window_sheets(
            video, probe_info, win_s, win_e, cfg.refine_fps,
            work_dir / "refine_sheets", prefix, cfg, roi_region=roi,
        )
        if not sheets:
            return fallback_ms, "review", False

        # Ask model on the primary boundary sheet (for +-1s @ 12fps, ~12-16 frames -> 2-3 sheets)
        target_sheet = sheets[0] if edge_type == "start_edge" else sheets[-1]
        msgs = prompt_builder.build_refine_edge_messages(
            target_sheet,
            edge_type=edge_type,
            category=span.category,
            region=span.region,
            evidence=span.evidence,
        )
        try:
            res = await llm_client.call_json_with_validation(
                msgs,
                lambda d, sh=target_sheet: validate_refine_response(d, sh, edge_type),
                format_hint=sheet_constraints(target_sheet, edge_type),
                priority=Priority.REFINE,
                cache_tag=f"refine:{prefix}:{target_sheet.sheet_id}",
            )
        except ValidationExhaustedError:
            return fallback_ms, "review", False

        if res.get("decision") == "review":
            decision = "review"
        if res.get("none_hit"):
            return fallback_ms, decision, True

        bfid = res.get("boundary_frame_id")
        cell = target_sheet.cell_by_frame_id(bfid) if bfid else None
        if res.get("all_hit") and expand < cfg.refine_max_expands:
            if edge_type == "start_edge" and win_s > 0:
                win_e = win_s + 200
                win_s = max(0, win_s - pad)
                continue
            if edge_type == "end_edge" and win_e < duration_ms:
                win_s = max(0, win_e - 200)
                win_e = min(duration_ms, win_e + pad)
                continue

        if cell is not None:
            return (cell.pts_ms if edge_type == "start_edge" else cell.cover_end_ms), decision, True
        return fallback_ms, decision, True

    return fallback_ms, decision, True


async def run_vision_funnel(
    video: str | Path,
    probe_info: Dict[str, Any],
    preprocess_res: PreprocessResult,
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    work_dir: Path,
    cfg: PipelineConfig,
) -> VisionFunnelResult:
    """Execute full 3-stage visual funnel and return verified visual Findings + coverage."""
    duration_ms = int(probe_info.get("source_duration_ms") or 0)
    incomplete_intervals: List[List[int]] = []

    # Stage 0: Early Exit for always-on overlays
    emit("vision_funnel", f"视觉检测 · {len(preprocess_res.sheets)} 张粗扫拼图")
    if cfg.early_exit_enabled:
        always_on = await _run_early_exit_probe(
            video, probe_info, work_dir, llm_client, prompt_builder, cfg
        )
        if always_on:
            return VisionFunnelResult(
                findings=[
                    Finding(
                        id="v_always_on",
                        start_ms=0,
                        end_ms=duration_ms,
                        channel="visual",
                        track_id="f000000",
                        category="shopping_cart",
                        evidence="Early-exit 2-pass probe confirmed fixed overlay across 100% of video",
                        decision="cut",
                        region="full_frame",
                        source_stage="early_exit",
                    )
                ],
                visual_coverage="complete",
                early_exit_no_content=True,
                stats={"early_exit_triggered": True, "coarse_sheets": 0, "refine_calls": 0},
            )

    # Stage 1: Coarse Contact Sheets concurrently
    raw_hits: List[Tuple[int, int, str, str, str, str, str]] = []

    async def _scan_sheet(sheet: SheetMeta, stage_tag: str) -> None:
        msgs = prompt_builder.build_coarse_vision_messages(sheet)
        try:
            res = await llm_client.call_json_with_validation(
                msgs,
                lambda d, sh=sheet: validate_coarse_response(d, sh),
                format_hint=sheet_constraints(sheet),
                priority=Priority.COARSE,
                cache_tag=f"{stage_tag}:{sheet.sheet_id}",
            )
        except ValidationExhaustedError:
            s_ms, e_ms = sheet.span_ms
            incomplete_intervals.append([s_ms, e_ms])
            return
        for h in res.get("hits") or []:
            cell = sheet.cell_by_index(int(h["cell_index"]))
            if cell is None:
                continue
            raw_hits.append((
                cell.cover_start_ms,
                cell.cover_end_ms,
                cell.frame_id,
                str(h["category"]),
                str(h["decision"]),
                str(h["region"]),
                str(h["evidence"]),
            ))

    await asyncio.gather(*[_scan_sheet(sh, "coarse") for sh in preprocess_res.sheets])
    emit("vision_funnel", f"粗扫完成，命中 {len(raw_hits)} 格")

    # Stage 1B: Check overlay_watch <1s flash windows not already hit by coarse scan
    flash_sheets_scanned = 0
    for idx, ow in enumerate(preprocess_res.overlay_windows):
        already_hit = any(not (ce <= ow.start_ms or cs >= ow.end_ms) for cs, ce, *_ in raw_hits)
        if already_hit:
            continue
        pad_s = max(0, ow.start_ms - 300)
        pad_e = min(duration_ms, ow.end_ms + 300)
        f_sheets = extract_window_sheets(
            video, probe_info, pad_s, pad_e, cfg.refine_fps,
            work_dir / "flash_sheets", f"flash_{idx:02d}", cfg,
        )
        flash_sheets_scanned += len(f_sheets)
        await asyncio.gather(*[_scan_sheet(sh, f"flash_{idx:02d}") for sh in f_sheets])

    # Stage 2: Local +-1.0s @ 12fps boundary refinement on every candidate span
    spans = _group_coarse_hits(raw_hits, duration_ms=duration_ms)
    findings: List[Finding] = []
    refine_tasks = []
    for idx, sp in enumerate(spans):
        refine_tasks.append((
            idx,
            sp,
            asyncio.create_task(_refine_single_edge(
                video, probe_info, sp, "start_edge", idx, work_dir, llm_client, prompt_builder, cfg
            )),
            asyncio.create_task(_refine_single_edge(
                video, probe_info, sp, "end_edge", idx, work_dir, llm_client, prompt_builder, cfg
            )),
        ))

    for idx, sp, t_start, t_end in refine_tasks:
        s_ms, dec_s, ok_s = await t_start
        e_ms, dec_e, ok_e = await t_end
        if not (ok_s and ok_e):
            incomplete_intervals.append([max(0, sp.start_ms - cfg.refine_window_pad_ms), min(duration_ms, sp.end_ms + cfg.refine_window_pad_ms)])
        final_s = max(0, min(s_ms, sp.start_ms))
        final_e = min(duration_ms, max(e_ms, sp.end_ms))
        if final_e <= final_s:
            final_s, final_e = sp.start_ms, sp.end_ms
        final_dec = "review" if ("review" in (sp.decision, dec_s, dec_e)) else "cut"
        findings.append(Finding(
            id=f"vis_{idx:04d}",
            start_ms=final_s,
            end_ms=final_e,
            channel="visual",
            track_id=sp.first_frame_id,
            category=sp.category,
            evidence=sp.evidence,
            decision=final_dec,
            region=sp.region,
            source_stage="vision_funnel",
        ))

    visual_cov = "incomplete" if incomplete_intervals else "complete"
    return VisionFunnelResult(
        findings=findings,
        visual_coverage=visual_cov,
        incomplete_intervals=incomplete_intervals,
        early_exit_no_content=False,
        stats={
            "early_exit_triggered": False,
            "coarse_sheets": len(preprocess_res.sheets),
            "overlay_watch_windows": len(preprocess_res.overlay_windows),
            "flash_sheets_scanned": flash_sheets_scanned,
            "refined_spans": len(spans),
        },
    )
