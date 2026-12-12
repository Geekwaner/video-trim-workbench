"""End-to-end single-video and batch async pipeline runner (Phase 1)."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from engines.probe import probe_video
from .asr_service import BaseASRService, create_asr_service
from .config import PipelineConfig
from .llm_client import DeepSeekClient, Priority, ValidationExhaustedError
from .models import Finding, ScanCoverage, Utterance, VideoRunResult, WordSpan
from .plan_engine import audio_responses_to_findings, build_cut_plan
from .preprocess import run_coarse_preprocess
from .prompt_builder import PromptBuilder, validate_audio_response
from .render_verify import render_and_verify_loop
from .vision_funnel import run_vision_funnel


def _ms_since(t0: float) -> int:
    return int(round((time.perf_counter() - t0) * 1000))


async def _run_audio_channel(
    audio_wavs: Dict[str, str],
    probe_info: Dict[str, Any],
    run_dir: Path,
    asr_service: BaseASRService,
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
) -> tuple[List[Finding], Dict[str, str], List[List[int]]]:
    """Run resident ASR + DeepSeek audio semantic analysis for every confirmed audio track."""
    transcript = await asyncio.to_thread(
        asr_service.transcribe_all_tracks,
        audio_wavs,
        probe_info,
        run_dir / "transcript.json",
    )
    status = transcript.get("status")
    if status == "no_audio_tracks":
        return [], {"none": "no_audio_tracks"}, []

    audio_cov: Dict[str, str] = {}
    audio_findings: List[Finding] = []
    incomplete: List[List[int]] = []
    dur = int(probe_info.get("source_duration_ms") or 0)

    for tr in transcript.get("tracks") or []:
        tid = str(tr["track_id"])
        if tr.get("status") != "ok":
            audio_cov[tid] = "incomplete"
            incomplete.append([0, dur])
            continue

        utts = [
            Utterance(
                utterance_id=u["utterance_id"],
                start_ms=int(u["start_ms"]),
                end_ms=int(u["end_ms"]),
                text=str(u["text"]),
                words=[WordSpan(**w) for w in (u.get("words") or [])],
            )
            for u in (tr.get("utterances") or [])
        ]
        if not utts:
            audio_cov[tid] = "no_speech"
            continue

        msgs = prompt_builder.build_audio_semantic_messages(tid, utts)
        try:
            res = await llm_client.call_json_with_validation(
                msgs,
                lambda d, u=utts, t=tid: validate_audio_response(d, u, t),
                priority=Priority.AUDIO,
                cache_tag=f"audio:{tid}:{len(utts)}",
            )
            audio_findings.extend(audio_responses_to_findings(tid, res.get("findings") or [], utts, cfg))
            audio_cov[tid] = "complete"
        except ValidationExhaustedError:
            audio_cov[tid] = "incomplete"
            incomplete.append([0, dur])

    return audio_findings, audio_cov, incomplete


async def run_single_video(
    video_path: str | Path,
    output_dir: Path,
    cfg: PipelineConfig,
    llm_client: DeepSeekClient,
    asr_service: BaseASRService,
    *,
    grid_override: Optional[str] = None,
    mode: str = "auto",
    user_confirmed: bool = False,
    fit_1080p: Optional[bool] = None,
    output_width: Optional[int] = None,
) -> VideoRunResult:
    """Run full pipeline on a single video: probe -> preprocess -> (vision || audio) -> plan -> render/verify."""
    video = Path(video_path).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    stage_ms: Dict[str, int] = {}
    prompt_builder = PromptBuilder(cfg)

    # 1. Probe
    t0 = time.perf_counter()
    probe_info = await asyncio.to_thread(
        probe_video, str(video), int(cfg.subprocess_timeouts_sec.get("probe", 15))
    )
    stage_ms["probe"] = _ms_since(t0)
    (output_dir / "probe.json").write_text(
        json.dumps(probe_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not probe_info.get("ok"):
        return VideoRunResult(
            video=str(video), output_dir=str(output_dir), qa_status="blocked",
            mode=mode, stage_ms=stage_ms, error=probe_info.get("error") or "probe failed",
        )

    # 2. Single-pass coarse preprocess (coarse frames + scene + overlay_watch + audio WAVs)
    t1 = time.perf_counter()
    try:
        prep = await asyncio.to_thread(
            run_coarse_preprocess, video, probe_info, work_dir, cfg, grid_override=grid_override
        )
    except Exception as exc:
        stage_ms["preprocess"] = _ms_since(t1)
        return VideoRunResult(
            video=str(video), output_dir=str(output_dir), qa_status="failed",
            mode=mode, stage_ms=stage_ms, error=f"preprocess failed: {exc}",
        )
    stage_ms["preprocess"] = _ms_since(t1)

    # 3. Parallel Vision Funnel + Resident GPU ASR -> Audio Semantic
    t2 = time.perf_counter()
    vis_task = asyncio.create_task(
        run_vision_funnel(video, probe_info, prep, llm_client, prompt_builder, work_dir, cfg)
    )
    aud_task = asyncio.create_task(
        _run_audio_channel(prep.audio_wavs, probe_info, output_dir, asr_service, llm_client, prompt_builder, cfg)
    )
    vis_res, (aud_findings, aud_cov, aud_incomplete) = await asyncio.gather(vis_task, aud_task)
    stage_ms["analyze"] = _ms_since(t2)

    all_incomplete = list(vis_res.incomplete_intervals) + list(aud_incomplete)
    scan_cov = ScanCoverage(
        visual=vis_res.visual_coverage,
        audio_tracks=aud_cov,
        incomplete_intervals=all_incomplete,
    )

    (output_dir / "findings_raw.json").write_text(
        json.dumps(
            {
                "vision_stats": vis_res.stats,
                "visual_findings": [f.to_plan_dict() for f in vis_res.findings],
                "audio_findings": [f.to_plan_dict() for f in aud_findings],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 4. Deterministic Plan & Risk Engine
    t3 = time.perf_counter()
    plan, review_md = build_cut_plan(
        probe_info, vis_res.findings, aud_findings, scan_cov, cfg,
        mode=mode, user_confirmed=user_confirmed,
    )
    stage_ms["plan"] = _ms_since(t3)
    plan_path = output_dir / "cut-plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "review_summary.md").write_text(review_md, encoding="utf-8")

    if mode == "preview" or plan["qa_status"] != "passed":
        return VideoRunResult(
            video=str(video),
            output_dir=str(output_dir),
            qa_status=plan["qa_status"],
            mode=mode,
            cut_plan_path=str(plan_path),
            removed_fraction=float(plan.get("removed_fraction") or 0.0),
            stage_ms=stage_ms,
            llm_stats=llm_client.stats(),
            review_reason=plan.get("review_reason"),
        )

    # 5. Render + Hard Verify + Targeted Soft Verify + Residual Patch Loop
    t4 = time.perf_counter()
    rv = await render_and_verify_loop(
        video, probe_info, vis_res.findings, aud_findings, scan_cov, plan,
        output_dir, llm_client, prompt_builder, cfg,
        user_confirmed=user_confirmed, fit_1080p=fit_1080p, output_width=output_width,
    )
    stage_ms["render_verify"] = _ms_since(t4)

    return VideoRunResult(
        video=str(video),
        output_dir=str(output_dir),
        qa_status=rv["qa_status"],
        mode=mode,
        cleaned_mp4=rv.get("cleaned_mp4"),
        cut_plan_path=str(plan_path),
        removed_fraction=float(plan.get("removed_fraction") or 0.0),
        passes=int(rv.get("passes") or 0),
        stage_ms=stage_ms,
        llm_stats=llm_client.stats(),
        error=rv.get("error"),
        review_reason=rv.get("review_reason"),
    )


async def run_batch(
    video_paths: Sequence[str | Path],
    batch_dir: Optional[Path],
    cfg: PipelineConfig,
    *,
    concurrency: int = 4,
    grid_override: Optional[str] = None,
    mode: str = "auto",
    user_confirmed: bool = False,
    fit_1080p: Optional[bool] = None,
    output_width: Optional[int] = None,
) -> List[VideoRunResult]:
    """Process a batch of videos concurrently sharing one resident ASR service and DeepSeekClient."""
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(batch_dir) if batch_dir else (cfg.output_root / f"batch-{ts}")
    root.mkdir(parents=True, exist_ok=True)

    asr_service = create_asr_service(cfg)
    sem = asyncio.Semaphore(max(1, concurrency))
    results: List[VideoRunResult] = []

    async with DeepSeekClient(cfg) as llm_client:
        async def _worker(vp: str | Path) -> VideoRunResult:
            p = Path(vp)
            out_dir = root / p.stem
            async with sem:
                return await run_single_video(
                    p, out_dir, cfg, llm_client, asr_service,
                    grid_override=grid_override, mode=mode,
                    user_confirmed=user_confirmed, fit_1080p=fit_1080p,
                    output_width=output_width,
                )

        results = list(await asyncio.gather(*[_worker(v) for v in video_paths]))
        summary = {
            "batch_dir": str(root),
            "total": len(results),
            "counts": {
                st: sum(1 for r in results if r.qa_status == st)
                for st in ("passed", "preview", "needs_review", "no_content", "blocked", "failed")
            },
            "llm_stats": llm_client.stats(),
            "results": [r.to_dict() for r in results],
        }
        (root / "batch_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return results
