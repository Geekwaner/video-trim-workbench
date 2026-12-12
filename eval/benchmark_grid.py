#!/usr/bin/env python3
"""Grid benchmark evaluator for 0.mp4~4.mp4 (1x1 vs 2x2 vs 3x2 vs 4x2).

Measures per-grid:
  - Event-level Recall & Precision (when eval/ground_truth/<stem>.json is provided)
  - Interval IoU against ground truth (or against 1x1 baseline if no ground truth exists)
  - Coarse sheet count, total API requests, total tokens, and wall-clock time
Outputs eval_report.json and eval_report.md.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from engines.cut import merge
from pipeline.asr_service import create_asr_service
from pipeline.config import PipelineConfig
from pipeline.llm_client import DeepSeekClient
from pipeline.runner import output_names, run_single_video
from pipeline.logging_hub import scope, emit


def _interval_iou(
    pred: Sequence[Tuple[int, int]], truth: Sequence[Tuple[int, int]]
) -> float:
    p = merge(pred, 0)
    t = merge(truth, 0)
    if not p and not t:
        return 1.0
    if not p or not t:
        return 0.0
    inter = 0
    for ps, pe in p:
        for ts, te in t:
            u = max(ps, ts)
            v = min(pe, te)
            if u < v:
                inter += v - u
    union = sum(e - s for s, e in merge(list(p) + list(t), 0))
    return round(inter / union, 4) if union > 0 else 0.0


def _event_recall_precision(
    pred_events: Sequence[Tuple[int, int]],
    gt_events: Sequence[Tuple[int, int]],
    min_overlap_ms: int = 100,
) -> Tuple[float, float, int, int]:
    if not gt_events:
        return (1.0 if not pred_events else 1.0, 1.0 if not pred_events else 0.0, 0, len(pred_events))
    matched_gt = 0
    for gs, ge in gt_events:
        if any(min(pe, ge) - max(ps, gs) >= min_overlap_ms for ps, pe in pred_events):
            matched_gt += 1
    matched_pred = 0
    for ps, pe in pred_events:
        if any(min(pe, ge) - max(ps, gs) >= min_overlap_ms for gs, ge in gt_events):
            matched_pred += 1
    recall = round(matched_gt / len(gt_events), 4)
    prec = round(matched_pred / len(pred_events), 4) if pred_events else 0.0
    return recall, prec, matched_gt, len(gt_events)


def _load_ground_truth(gt_dir: Optional[Path], stem: str) -> Optional[List[Tuple[int, int]]]:
    if not gt_dir:
        return None
    p = gt_dir / f"{stem}.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return [(int(e["start_ms"]), int(e["end_ms"])) for e in (data.get("events") or [])]
    except Exception:
        return None


async def run_grid_benchmark(
    video_paths: Sequence[Path],
    grids: Sequence[str],
    cfg: PipelineConfig,
    *,
    gt_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    dispatch=None,
) -> Dict[str, Any]:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(out_dir) if out_dir else (cfg.output_root / f"eval-grid-{ts}")
    root.mkdir(parents=True, exist_ok=True)

    asr_service = create_asr_service(cfg)
    grid_summaries: Dict[str, Any] = {}
    baseline_deletes: Dict[str, List[Tuple[int, int]]] = {}
    names = output_names(video_paths)

    for grid in grids:
        grid_dir = root / f"grid_{grid}"
        grid_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        per_video = []

        async with DeepSeekClient(cfg) as llm_client:
            for vp in video_paths:
                if dispatch and not await dispatch():
                    return {"stopped": True}
                v_out = grid_dir / names[vp]
                with scope(root=root):
                    emit("runner", f"评测 {grid} · {vp.name}")
                    res = await run_single_video(
                        vp, v_out, cfg, llm_client, asr_service,
                        grid_override=grid, mode="preview",
                    )
                if res.qa_status in ("blocked", "failed"):
                    raise RuntimeError(res.error or "样片处理失败，无法计算指标")
                plan_deletes: List[Tuple[int, int]] = []
                if res.cut_plan_path and Path(res.cut_plan_path).is_file():
                    pl = json.loads(Path(res.cut_plan_path).read_text(encoding="utf-8"))
                    plan_deletes = [(int(d["start_ms"]), int(d["end_ms"])) for d in pl.get("delete_intervals") or []]
                if grid == grids[0]:
                    baseline_deletes[vp.name] = plan_deletes

                gt = _load_ground_truth(gt_dir, vp.stem)
                ref = gt if gt is not None else baseline_deletes.get(vp.name, [])
                ref_type = "ground_truth" if gt is not None else f"baseline({grids[0]})"
                recall, prec, hit_n, total_n = _event_recall_precision(plan_deletes, ref)
                iou = _interval_iou(plan_deletes, ref)

                per_video.append({
                    "video": vp.name,
                    "qa_status": res.qa_status,
                    "ref_type": ref_type,
                    "pred_count": len(plan_deletes),
                    "ref_count": total_n,
                    "event_recall": recall,
                    "event_precision": prec,
                    "interval_iou": iou,
                    "stage_ms": res.stage_ms,
                })

            elapsed_s = round(time.perf_counter() - t0, 2)
            llm_st = llm_client.stats()

        avg_recall = round(sum(x["event_recall"] for x in per_video) / max(1, len(per_video)), 4)
        avg_prec = round(sum(x["event_precision"] for x in per_video) / max(1, len(per_video)), 4)
        avg_iou = round(sum(x["interval_iou"] for x in per_video) / max(1, len(per_video)), 4)

        grid_summaries[grid] = {
            "grid": grid,
            "videos": len(per_video),
            "elapsed_s": elapsed_s,
            "avg_event_recall": avg_recall,
            "avg_event_precision": avg_prec,
            "avg_interval_iou": avg_iou,
            "llm_stats": llm_st,
            "per_video": per_video,
        }

    report = {
        "eval_dir": str(root),
        "grids": list(grids),
        "videos": [p.name for p in video_paths],
        "summaries": grid_summaries,
    }
    (root / "eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# 视觉网格对照基准评测报告",
        "",
        f"- 样片数：{len(video_paths)}（{', '.join(p.name for p in video_paths)}）",
        f"- 对照网格：{', '.join(grids)}",
        "",
        "| 网格 | 平均事件 Recall | 平均事件 Precision | 平均区间 IoU | API 请求数 | 总 Token | 耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for g in grids:
        s = grid_summaries[g]
        st = s["llm_stats"]
        md_lines.append(
            f"| `{g}` | {s['avg_event_recall']:.4f} | {s['avg_event_precision']:.4f} | "
            f"{s['avg_interval_iou']:.4f} | {st['requests']} (hit {st['cache_hits']}) | "
            f"{st['total_tokens']} | {s['elapsed_s']} |"
        )
    (root / "eval_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
