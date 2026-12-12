"""Render + Hard Verify + Targeted Soft Verify + Residual Auto-Patch Loop.

Workflow:
  1. Render kept segments via engines.cut.render() (NVENC slot lock + hybrid seek + time_map.json)
  2. Hard verify via engines.cut.verify() (duration, exact stream count, full decode, splice A/V sync <=40ms)
  3. Targeted soft verify on cleaned.mp4:
       - +-1.5s @ 8fps sheets around every splice point
       - 0.5fps spot-check sheets across the full output
  4. If residual detected & pass < max_residual_passes (3):
       - Map residual cleaned_ms -> source_ms via time_map.json
       - Rebuild cut-plan.json with expanded deletes and re-render
  5. When passed & cleanup_work_on_pass=True: delete _work/ immediately to reclaim disk space.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engines.cut import (
    cleanup_segments,
    evaluate_plan,
    map_cleaned_interval_to_source,
    render as cut_render,
    verify as cut_verify,
)
from engines.probe import probe_video
from .config import PipelineConfig
from .logging_hub import emit
from .llm_client import DeepSeekClient, Priority, ValidationExhaustedError
from .models import Finding, ScanCoverage
from .plan_engine import build_cut_plan
from .preprocess import extract_window_sheets
from .prompt_builder import PromptBuilder, sheet_constraints, validate_coarse_response


async def _targeted_visual_verify(
    cleaned_mp4: Path,
    time_map: Dict[str, Any],
    work_dir: Path,
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
    pass_num: int,
) -> Tuple[List[Tuple[int, int, str]], List[List[int]], int]:
    """Inspect splice points (+-1.5s @ 8fps) + full-output 0.5fps spot-check.

    Returns (residual_cleaned_intervals, incomplete_intervals, sheets_checked).
    """
    cleaned_probe = probe_video(str(cleaned_mp4), timeout=int(cfg.subprocess_timeouts_sec.get("probe", 15)))
    cleaned_dur = int(cleaned_probe.get("source_duration_ms") or time_map.get("cleaned_duration_ms") or 0)
    # A later manual edit may shorten the output. Isolate previous frame files.
    verify_dir = work_dir / f"verify_p{pass_num}_{time.time_ns()}"

    all_sheets = []
    incomplete: List[List[int]] = []
    # 1. High-density sheets around every splice point
    for idx, sp_ms in enumerate(time_map.get("splice_points_ms") or []):
        s_ms = max(0, int(sp_ms) - cfg.verify_splice_pad_ms)
        e_ms = min(cleaned_dur, int(sp_ms) + cfg.verify_splice_pad_ms)
        sheets = extract_window_sheets(
            cleaned_mp4, cleaned_probe, s_ms, e_ms, cfg.verify_splice_fps,
            verify_dir, f"splice_{idx:02d}", cfg,
        )
        if not sheets:
            incomplete.append([s_ms, e_ms])
        all_sheets.extend(sheets)

    # 2. Low-rate full-output spot check (0.5 fps)
    if cleaned_dur > 0 and cfg.verify_full_fps > 0:
        spot_sheets = extract_window_sheets(
            cleaned_mp4, cleaned_probe, 0, cleaned_dur, cfg.verify_full_fps,
            verify_dir, "spot_full", cfg,
        )
        if not spot_sheets:
            incomplete.append([0, cleaned_dur])
        all_sheets.extend(spot_sheets)

    residuals: List[Tuple[int, int, str]] = []

    async def _check_sheet(sh) -> None:
        msgs = prompt_builder.build_verify_vision_messages(sh)
        try:
            res = await llm_client.call_json_with_validation(
                msgs,
                lambda d, s=sh: validate_coarse_response(d, s),
                format_hint=sheet_constraints(sh),
                priority=Priority.VERIFY,
                cache_tag=f"verify_p{pass_num}:{sh.sheet_id}",
                use_cache=False,  # Output verification must never reuse stale cache
            )
        except ValidationExhaustedError:
            s_ms, e_ms = sh.span_ms
            incomplete.append([s_ms, e_ms])
            return
        for h in res.get("hits") or []:
            cell = sh.cell_by_index(int(h["cell_index"]))
            if cell is None:
                continue
            if h["decision"] == "review":
                incomplete.append([cell.cover_start_ms, cell.cover_end_ms])
                continue
            residuals.append((
                cell.cover_start_ms,
                cell.cover_end_ms,
                f"[verify residual/{h['category']}] {h['evidence']}",
            ))

    await asyncio.gather(*[_check_sheet(sh) for sh in all_sheets])
    return residuals, incomplete, len(all_sheets)


async def render_and_verify_loop(
    video: str | Path,
    probe_info: Dict[str, Any],
    visual_findings: List[Finding],
    audio_findings: List[Finding],
    scan_coverage: ScanCoverage,
    initial_plan: Dict[str, Any],
    run_dir: Path,
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
    *,
    user_confirmed: bool = False,
    fit_1080p: Optional[bool] = None,
    output_width: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute render -> hard verify -> targeted soft verify -> residual patch (up to 3 passes)."""
    settings = cfg.workflow_settings or {}
    max_passes = int(settings.get("max_residual_passes", 3))
    work_dir = run_dir / "_work"
    use_fit = cfg.fit_1080p if fit_1080p is None else fit_1080p
    use_width = cfg.output_width if output_width is None else output_width

    plan = initial_plan
    extra_deletes: List[Tuple[int, int, str]] = []
    if "manual_edits" in initial_plan:
        # The reviewer edited buffered intervals. Never reapply rejected raw hits.
        extra_deletes.extend((d["start_ms"], d["end_ms"], d["reason"])
                             for d in initial_plan["delete_intervals"])
    history: List[Dict[str, Any]] = []

    for pass_num in range(1, max_passes + 1):
        ev = evaluate_plan(plan, settings, probe_info=probe_info, confirm_high_removal=user_confirmed)
        if not ev["valid"] or not ev["can_render"]:
            return {
                "qa_status": "no_content" if not plan.get("keep_intervals") else "needs_review",
                "passes": pass_num,
                "cleaned_mp4": None,
                "verify_history": history,
                "review_reason": plan.get("review_reason") or "; ".join(ev["errors"] + ev["warnings"]),
            }

        out_mp4 = run_dir / (f"cleaned_p{pass_num}.mp4" if pass_num > 1 else "cleaned.mp4")
        if out_mp4.exists():
            out_mp4.unlink()

        emit("cut_nvenc", f"第 {pass_num} 轮渲染", removed_fraction=plan["removed_fraction"])
        started = time.monotonic()
        rr = await asyncio.to_thread(
            cut_render,
            str(video),
            plan,
            out_mp4,
            settings,
            cfg.hwaccel,
            probe_info=probe_info,
            fit_1080p=use_fit,
            output_width=use_width,
            nvenc_max_slots=cfg.nvenc_max_slots,
            audio_edge_fade_ms=cfg.audio_edge_fade_ms,
            work_dir=work_dir,
            timeouts=cfg.subprocess_timeouts_sec,
        )
        if not rr.get("ok"):
            return {
                "qa_status": "failed",
                "passes": pass_num,
                "cleaned_mp4": None,
                "error": rr.get("error"),
                "verify_history": history,
            }

        if rr.get("fallback_to_cpu"):
            emit("cut_nvenc", f"已改用 CPU 渲染 · {rr['fallback_reason']}", "WARN")
        emit("cut_nvenc", f"渲染完成 · {rr.get('encoder')}", elapsed_ms=int((time.monotonic()-started)*1000))
        emit("verify", "开始音画校验与视觉复检")
        started = time.monotonic()
        time_map = rr.get("time_map") or {}
        hard_v = await asyncio.to_thread(
            cut_verify,
            out_mp4,
            ev["expected_keep_ms"],
            settings,
            ffprobe_bin=rr.get("ffprobe") or "ffprobe",
            ffmpeg_bin=rr.get("ffmpeg") or "ffmpeg",
            expected_audio_count=rr.get("expected_audio_count"),
            splice_points_ms=time_map.get("splice_points_ms"),
            fit_1080p=use_fit,
            output_width=use_width,
            timeouts=cfg.subprocess_timeouts_sec,
        )
        if not hard_v.get("ok"):
            history.append({"pass": pass_num, "render": rr, "hard_verify": hard_v})
            return {
                "qa_status": "failed",
                "passes": pass_num,
                "cleaned_mp4": None,
                "error": f"hard verify failed at stage={hard_v.get('stage')}: {hard_v}",
                "verify_history": history,
            }

        residuals, verify_incomplete, sheets_checked = await _targeted_visual_verify(
            out_mp4, time_map, work_dir, llm_client, prompt_builder, cfg, pass_num
        )
        pass_rec = {
            "pass": pass_num,
            "render": {k: v for k, v in rr.items() if k != "time_map"},
            "hard_verify": hard_v,
            "soft_verify": {
                "sheets_checked": sheets_checked,
                "residuals_found": len(residuals),
                "incomplete_intervals": verify_incomplete,
                "disclaimer": "自动复检通过仅代表本轮抽帧未检出，不保证零漏检。",
            },
        }
        history.append(pass_rec)
        emit("verify", f"复检 {sheets_checked} 张，残留 {len(residuals)} 处，未覆盖 {len(verify_incomplete)} 处",
             "WARN" if residuals or verify_incomplete else "INFO", int((time.monotonic()-started)*1000))

        if not residuals and not verify_incomplete:
            final_mp4 = run_dir / "cleaned.mp4"
            if out_mp4 != final_mp4:
                shutil.move(str(out_mp4), str(final_mp4))
            verify_report = {
                "ok": True,
                "qa_status": "passed",
                "passes": pass_num,
                "output": str(final_mp4),
                "history": history,
                "disclaimer": "自动复检通过仅代表本轮抽帧未检出，不保证零漏检。",
            }
            (run_dir / "verify.json").write_text(
                json.dumps(verify_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if rr.get("segment_dir"):
                cleanup_segments(rr["segment_dir"])
            if cfg.cleanup_work_on_pass and work_dir.is_dir():
                shutil.rmtree(work_dir, ignore_errors=True)
            return {
                "qa_status": "passed",
                "passes": pass_num,
                "cleaned_mp4": str(final_mp4),
                "verify_report": verify_report,
            }

        # Residuals or verify incomplete: map back to source_ms and patch if passes remain
        if verify_incomplete or pass_num >= max_passes:
            verify_report = {
                "ok": False,
                "qa_status": "needs_review",
                "passes": pass_num,
                "history": history,
                "reason": "verify_incomplete" if verify_incomplete else "residual_after_max_passes",
            }
            (run_dir / "verify.json").write_text(
                json.dumps(verify_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return {
                "qa_status": "needs_review",
                "passes": pass_num,
                "cleaned_mp4": None,
                "verify_report": verify_report,
                "review_reason": verify_report["reason"],
            }

        vis_buf = int(settings.get("visual_buffer_ms", 250))
        emit("verify", "映射残留区间并修补裁剪计划", "WARN")
        for r_start, r_end, r_reason in residuals:
            for src_s, src_e in map_cleaned_interval_to_source(time_map, r_start, r_end):
                extra_deletes.append((src_s - vis_buf, src_e + vis_buf, r_reason))

        plan, review_md = build_cut_plan(
            probe_info, visual_findings, audio_findings, scan_coverage, cfg,
            mode="auto", user_confirmed=user_confirmed,
            extra_delete_intervals=extra_deletes, pass_num=pass_num + 1,
        )
        if "manual_edits" in initial_plan:
            plan["findings"] = initial_plan["findings"]
            plan["manual_edits"] = initial_plan["manual_edits"] + [
                {"start_ms": max(0, s), "end_ms": min(plan["source_duration_ms"], e),
                 "decision": "cut", "reason": reason}
                for s, e, reason in extra_deletes[len(initial_plan["delete_intervals"]):]
            ]
        (run_dir / "cut-plan.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (run_dir / "review_summary.md").write_text(review_md, encoding="utf-8")

    return {"qa_status": "needs_review", "passes": max_passes, "cleaned_mp4": None}
