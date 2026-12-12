"""End-to-end single-video and batch async pipeline runner (Phase 1)."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from engines.probe import probe_video
from .asr_service import BaseASRService, create_asr_service
from .config import PipelineConfig
from .logging_hub import current, emit, redact, scope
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
    transcript: Dict[str, Any],
    probe_info: Dict[str, Any],
    llm_client: DeepSeekClient,
    prompt_builder: PromptBuilder,
    cfg: PipelineConfig,
) -> tuple[List[Finding], Dict[str, str], List[List[int]]]:
    """Analyze the successfully transcribed tracks."""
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
    video_path: str | Path, output_dir: Path, cfg: PipelineConfig,
    llm_client: DeepSeekClient, asr_service: BaseASRService, **options,
) -> VideoRunResult:
    video = Path(video_path).resolve()
    output_dir = output_dir.resolve()
    with scope(root=current().get("root", output_dir), video_id=video.name,
               directory=output_dir, secret=cfg.deepseek_api_key):
        started = time.perf_counter()
        emit("probe", "开始探测", event="start")
        try:
            result = await _process_video(video, output_dir, cfg, llm_client, asr_service, **options)
        except Exception as exc:
            result = VideoRunResult(str(video), str(output_dir), "failed",
                                    options.get("mode", "auto"), error=redact(exc))
        if result.error:
            result.error = redact(result.error)
        result.stage_ms["total"] = _ms_since(started)
        saved = result.to_dict()
        saved["render_options"] = {
            "hwaccel": cfg.hwaccel,
            "fit_1080p": options.get("fit_1080p"),
            "output_width": options.get("output_width"),
        }
        (output_dir / "result.json").write_text(
            json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        emit("runner", result.error or result.review_reason or result.qa_status,
             "ERROR" if result.error else "WARN" if result.qa_status == "needs_review" else "INFO",
             result.stage_ms["total"], event="finish", status=result.qa_status)
        return result


async def _process_video(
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
    emit("probe", "探测结束", elapsed_ms=stage_ms["probe"])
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
    emit("preprocess", "抽帧与提取音轨")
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

    emit("preprocess", "预处理完成", elapsed_ms=stage_ms["preprocess"])
    (output_dir / "sheets.json").write_text(
        json.dumps([sh.to_dict() for sh in prep.sheets], ensure_ascii=False), encoding="utf-8")
    # 3. Validate local transcription before making any paid requests for this video.
    t2 = time.perf_counter()
    transcript = await asyncio.to_thread(
        asr_service.transcribe_all_tracks, prep.audio_wavs, probe_info, output_dir / "transcript.json"
    )
    stage_ms["asr"] = _ms_since(t2)
    if transcript["status"] == "incomplete":
        errors = "，".join(
            f"{tr['track_id']} {tr.get('reason') or tr['status']}"
            for tr in transcript["tracks"] if tr.get("status") != "ok"
        )
        return VideoRunResult(
            video=str(video), output_dir=str(output_dir), qa_status="blocked", mode=mode,
            stage_ms=stage_ms, error=f"音轨转写未完成，未调用付费接口。{errors}",
        )
    t2 = time.perf_counter()
    vis_task = asyncio.create_task(
        run_vision_funnel(video, probe_info, prep, llm_client, prompt_builder, work_dir, cfg)
    )
    aud_task = asyncio.create_task(
        _run_audio_channel(transcript, probe_info, llm_client, prompt_builder, cfg)
    )
    channels = await asyncio.gather(vis_task, aud_task, return_exceptions=True)
    for channel in channels:
        if isinstance(channel, BaseException):
            raise channel
    vis_res, (aud_findings, aud_cov, aud_incomplete) = channels
    stage_ms["analyze"] = _ms_since(t2)
    emit("vision_funnel", "音画分析完成", elapsed_ms=stage_ms["analyze"])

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
    emit("plan", "生成裁剪计划")
    plan, review_md = build_cut_plan(
        probe_info, vis_res.findings, aud_findings, scan_cov, cfg,
        mode=mode, user_confirmed=user_confirmed,
    )
    stage_ms["plan"] = _ms_since(t3)
    emit("plan", f"计划删减 {plan['removed_fraction']:.1%}", elapsed_ms=stage_ms["plan"],
         removed_fraction=plan["removed_fraction"])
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
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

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


def output_names(video_paths):
    """Keep the original stem layout except for duplicate or reserved names."""
    paths = [Path(p) for p in video_paths]
    counts = Counter(p.stem.casefold() for p in paths)
    used = {"logs", "batch_summary.json", ".", ".."}
    names = {}
    for p in paths:
        name = p.stem if counts[p.stem.casefold()] == 1 else p.name
        while name.casefold() in used:
            name = "video-" + name
        names[p] = name
        used.add(name.casefold())
    return names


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
    dispatch=None,
    rescan_of: Optional[Path] = None,
) -> List[VideoRunResult]:
    """Process a batch of videos concurrently sharing one resident ASR service and DeepSeekClient."""
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(batch_dir) if batch_dir else (cfg.output_root / f"batch-{ts}")
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    asr_service = create_asr_service(cfg)
    sem = asyncio.Semaphore(max(1, concurrency))
    names = output_names(video_paths)
    results: List[VideoRunResult] = []

    async with DeepSeekClient(cfg) as llm_client:
        async def _worker(vp: str | Path) -> Optional[VideoRunResult]:
            p = Path(vp)
            out_dir = root / names[p]
            async with sem:
                if dispatch and not await dispatch():
                    return None
                return await run_single_video(
                    p, out_dir, cfg, llm_client, asr_service,
                    grid_override=grid_override, mode=mode,
                    user_confirmed=user_confirmed, fit_1080p=fit_1080p,
                    output_width=output_width,
                )

        with scope(root=root):
            results = [r for r in await asyncio.gather(*[_worker(v) for v in video_paths]) if r]
        summary = {
            "batch_dir": str(root),
            "elapsed_s": round(time.monotonic() - started, 2),
            "total": len(results),
            "counts": {
                st: sum(1 for r in results if r.qa_status == st)
                for st in ("passed", "preview", "needs_review", "no_content", "blocked", "failed")
            },
            "llm_stats": llm_client.stats(),
            "results": [r.to_dict() for r in results],
        }
        if rescan_of is not None:
            summary["rescan_of"] = str(rescan_of)
        (root / "batch_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return results
