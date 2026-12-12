#!/usr/bin/env python3
"""Deterministic N-concurrency stress & resource benchmark for remove-commerce-overlays.

Examples:
  # Dry-run check (verify videos, plans, GPU detection without running load):
  python bench/run_benchmark.py --dry-run

  # Standard 5-concurrency peak test (default discrete GPU priority):
  python bench/run_benchmark.py --concurrency 5

  # Ladder comparison (1-way baseline -> 5-way peak, best for 100-way extrapolation):
  python bench/run_benchmark.py --concurrency 1,5

  # Isolate rendering only (compare GPU vs CPU rendering):
  python bench/run_benchmark.py --concurrency 5 --stages cut --hwaccel discrete
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from monitor import DEFAULT_SKILL_DIR, ResourceMonitor, detect_hardware_snapshot  # noqa: E402
import report_gen  # noqa: E402

VALID_STAGES = ("probe", "scan", "cut", "verify_scan")


def _resolve_skill_dir(user_path: Optional[str]) -> Path:
    candidates = []
    if user_path:
        candidates.append(Path(user_path))
    if os.environ.get("RCO_SKILL_DIR"):
        candidates.append(Path(os.environ["RCO_SKILL_DIR"]))
    candidates.extend([
        DEFAULT_SKILL_DIR,
        Path.home() / ".codex" / "skills" / "remove-commerce-overlays",
        Path.home() / ".workbuddy" / "skills" / "remove-commerce-overlays",
    ])
    for c in candidates:
        if (c / "scripts" / "cut.py").is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate remove-commerce-overlays skill directory. Pass --skill-dir."
    )


def _default_model() -> str:
    env_json = Path.home() / ".cache" / "remove-commerce-overlays" / "environment.json"
    if env_json.is_file():
        try:
            d = json.loads(env_json.read_text(encoding="utf-8"))
            if d.get("model"):
                return str(d["model"])
        except Exception:
            pass
    return "small"


def _discover_videos(workspace: Path, explicit: Optional[List[str]]) -> List[Path]:
    if explicit:
        vids = [Path(v).resolve() for v in explicit]
        missing = [str(v) for v in vids if not v.is_file()]
        if missing:
            raise FileNotFoundError("Missing video(s): " + ", ".join(missing))
        return vids
    vids = sorted(workspace.glob("*.mp4"), key=lambda p: p.name)
    if not vids:
        raise FileNotFoundError(
            "No *.mp4 files found in %s. Pass --videos explicitly." % workspace
        )
    return [v.resolve() for v in vids]


def _find_existing_cut_plan(workspace: Path, video: Path) -> Optional[Path]:
    out_root = workspace / "output"
    if not out_root.is_dir():
        return None
    matches = sorted(
        out_root.glob("%s-*/cut-plan.json" % video.stem),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0].resolve() if matches else None


def _make_synthetic_plan(probe_json: Path, dest_plan: Path) -> Path:
    """Create a valid 3-cut (~15% removed) cut-plan.json when no real plan exists."""
    data = json.loads(probe_json.read_text(encoding="utf-8"))
    dur = int(data["probe"]["source_duration_ms"])
    tracks = data["probe"].get("audio_tracks") or []
    d1 = (int(dur * 0.05), int(dur * 0.10))
    d2 = (int(dur * 0.40), int(dur * 0.46))
    d3 = (int(dur * 0.78), int(dur * 0.83))
    deletes = [x for x in (d1, d2, d3) if x[1] > x[0]]
    keeps: List[Tuple[int, int]] = []
    cur = 0
    for s, e in deletes:
        if s > cur:
            keeps.append((cur, s))
        cur = max(cur, e)
    if cur < dur:
        keeps.append((cur, dur))

    audio_cov = {t: "complete" for t in tracks} if tracks else {"none": "no_audio_tracks"}
    plan = {
        "source_duration_ms": dur,
        "scan_coverage": {
            "visual": "complete",
            "audio_tracks": audio_cov,
            "incomplete_intervals": [],
        },
        "findings": [
            {
                "id": "bench_%d" % i,
                "start_ms": s,
                "end_ms": e,
                "channel": "visual",
                "track_id": "f00000000",
                "category": "product_price",
                "evidence": "synthetic benchmark interval",
                "decision": "cut",
            }
            for i, (s, e) in enumerate(deletes)
        ],
        "delete_intervals": [{"start_ms": s, "end_ms": e, "reason": "bench"} for s, e in deletes],
        "keep_intervals": [{"start_ms": s, "end_ms": e, "reason": "keep"} for s, e in keeps],
        "review_intervals": [],
        "dropped_streams": [],
        "qa_status": "passed",
        "mode": "auto",
    }
    dest_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest_plan


def _run_cmd(cmd: List[str], env: Dict[str, str]) -> Tuple[int, float, str, str]:
    t0 = time.monotonic()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    return r.returncode, round(time.monotonic() - t0, 2), r.stdout, r.stderr


def _run_worker(
    worker_idx: int,
    concurrency: int,
    video: Path,
    existing_plan: Optional[Path],
    work_dir: Path,
    skill_dir: Path,
    stages: List[str],
    hwaccel: str,
    model: str,
    barriers: Dict[str, Optional[threading.Barrier]],
    monitor: ResourceMonitor,
) -> Dict[str, Any]:
    wname = "c%d_w%d_%s" % (concurrency, worker_idx, video.stem)
    wdir = work_dir / wname
    wdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["RCO_HWACCEL"] = hwaccel

    scripts = skill_dir / "scripts"
    rec: Dict[str, Any] = {
        "worker": wname,
        "video": str(video),
        "stages": {},
        "ok": True,
        "encoder_used": None,
        "asr_device": None,
        "error": None,
    }
    probe_out = wdir / "probe.json"
    cleaned_out = wdir / "cleaned.mp4"

    def wait_barrier(stage: str) -> None:
        b = barriers.get(stage)
        if b is not None:
            try:
                b.wait()
            except threading.BrokenBarrierError:
                pass
        if worker_idx == 0:
            monitor.set_phase("c%d_%s" % (concurrency, stage))

    # Stage 1: probe
    if "probe" in stages or (existing_plan is None and "cut" in stages):
        if "probe" in stages:
            wait_barrier("probe")
            monitor.record_event("stage_start", stage="c%d_probe" % concurrency, worker=wname)
        rc, dt_s, _, err = _run_cmd(
            [sys.executable, str(scripts / "probe.py"),
             "--video", str(video), "--out", str(probe_out)],
            env,
        )
        if "probe" in stages:
            rec["stages"]["probe_s"] = dt_s
            monitor.record_event("stage_end", stage="c%d_probe" % concurrency,
                                 worker=wname, detail={"rc": rc, "elapsed_s": dt_s})
        if rc != 0:
            rec["ok"] = False
            rec["error"] = "probe failed: " + err[-300:]
            return rec

    # Stage 2: scan (12fps + scene + faster-whisper)
    if "scan" in stages:
        wait_barrier("scan")
        monitor.record_event("stage_start", stage="c%d_scan" % concurrency, worker=wname)
        scan_dir = wdir / "scan"
        rc, dt_s, _, err = _run_cmd(
            [sys.executable, str(scripts / "scan.py"),
             "--video", str(video), "--out", str(scan_dir),
             "--transcribe", "--model", model, "--hwaccel", hwaccel],
            env,
        )
        rec["stages"]["scan_s"] = dt_s
        tr_file = scan_dir / "transcript.json"
        if tr_file.is_file():
            try:
                tr = json.loads(tr_file.read_text(encoding="utf-8"))
                rec["asr_device"] = "%s/%s" % (
                    tr.get("device_used", "cpu"), tr.get("compute_type_used", "int8")
                )
            except Exception:
                pass
        monitor.record_event("stage_end", stage="c%d_scan" % concurrency,
                             worker=wname, detail={"rc": rc, "elapsed_s": dt_s,
                                                   "asr_device": rec["asr_device"]})
        if rc != 0:
            rec["ok"] = False
            rec["error"] = "scan failed: " + err[-300:]
            return rec

    # Stage 3: cut (render + concat + full decode verify)
    if "cut" in stages:
        plan_path = existing_plan
        if plan_path is None:
            plan_path = _make_synthetic_plan(probe_out, wdir / "cut-plan.json")
        wait_barrier("cut")
        monitor.record_event("stage_start", stage="c%d_cut" % concurrency, worker=wname)
        rc, dt_s, out, err = _run_cmd(
            [sys.executable, str(scripts / "cut.py"),
             "--video", str(video), "--plan", str(plan_path),
             "--output", str(cleaned_out), "--hwaccel", hwaccel],
            env,
        )
        rec["stages"]["cut_s"] = dt_s
        try:
            payload = json.loads(out.strip())
            rinfo = payload.get("render", {})
            rec["encoder_used"] = "%s (%s)" % (
                rinfo.get("encoder", "?"),
                "GPU" if rinfo.get("hardware") else "CPU",
            )
            if rinfo.get("fallback_to_cpu"):
                rec["encoder_used"] += " [fallback]"
        except Exception:
            pass
        monitor.record_event("stage_end", stage="c%d_cut" % concurrency,
                             worker=wname, detail={"rc": rc, "elapsed_s": dt_s,
                                                   "encoder": rec["encoder_used"]})
        if rc != 0:
            rec["ok"] = False
            rec["error"] = "cut failed: " + (err or out)[-300:]
            return rec

    # Stage 4: verify_scan (16fps rescan of cleaned.mp4, matching Skill verify step)
    if "verify_scan" in stages:
        target_vid = cleaned_out if cleaned_out.is_file() else video
        wait_barrier("verify_scan")
        monitor.record_event("stage_start", stage="c%d_verify_scan" % concurrency, worker=wname)
        vdir = wdir / "verify_scan"
        rc, dt_s, _, err = _run_cmd(
            [sys.executable, str(scripts / "scan.py"),
             "--video", str(target_vid), "--out", str(vdir), "--fps", "16"],
            env,
        )
        rec["stages"]["verify_scan_s"] = dt_s
        monitor.record_event("stage_end", stage="c%d_verify_scan" % concurrency,
                             worker=wname, detail={"rc": rc, "elapsed_s": dt_s})
        if rc != 0:
            rec["ok"] = False
            rec["error"] = "verify_scan failed: " + err[-300:]
            return rec

    return rec


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic concurrent benchmark for remove-commerce-overlays"
    )
    ap.add_argument(
        "--concurrency",
        default="5",
        help="concurrency level(s), e.g. '5' or '1,5' for ladder comparison (default: 5)",
    )
    ap.add_argument(
        "--hwaccel",
        choices=("discrete", "auto", "cpu"),
        default="discrete",
        help="GPU acceleration policy passed to cut.py/scan.py (default: discrete)",
    )
    ap.add_argument(
        "--stages",
        default="probe,scan,cut,verify_scan",
        help="comma-separated stages from {probe,scan,cut,verify_scan} (default: all 4)",
    )
    ap.add_argument(
        "--no-sync-stages",
        action="store_true",
        help="do not align workers at stage boundaries (default aligns for true worst-case peak)",
    )
    ap.add_argument("--model", default=None, help="faster-whisper model (default: from environment.json)")
    ap.add_argument("--interval", type=float, default=0.5, help="monitor sample interval in seconds")
    ap.add_argument("--videos", nargs="+", default=None, help="explicit list of input video paths")
    ap.add_argument("--skill-dir", default=None, help="path to remove-commerce-overlays skill directory")
    ap.add_argument("--out", default=None, help="output report directory (default: benchmark_runs/bench-<ts>)")
    ap.add_argument("--keep-artifacts", action="store_true", help="keep temp frames/mp4 outputs after run")
    ap.add_argument("--dry-run", action="store_true", help="validate config and print plan without running")
    args = ap.parse_args()

    workspace = Path.cwd().resolve()
    skill_dir = _resolve_skill_dir(args.skill_dir)
    videos = _discover_videos(workspace, args.videos)
    model = args.model or _default_model()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s not in VALID_STAGES:
            print("Invalid stage %r; valid: %s" % (s, ", ".join(VALID_STAGES)), file=sys.stderr)
            return 2
    rounds_cfg = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    if not rounds_cfg or any(c <= 0 for c in rounds_cfg):
        print("Invalid --concurrency: %r" % args.concurrency, file=sys.stderr)
        return 2

    plans = {v: _find_existing_cut_plan(workspace, v) for v in videos}
    hw = detect_hardware_snapshot(skill_dir)

    print("=== remove-commerce-overlays 并发压测配置 ===")
    print("  Skill 目录   : %s" % skill_dir)
    print("  硬件概况     : %s (%sT) | RAM %s GB" % (
        hw.get("cpu_model"), hw.get("cpu_logical_cores"), hw.get("ram_total_gb")))
    print("  检出显卡     : %s" % (
        ", ".join("%s (%s)" % (g["name"], "独显" if g.get("discrete") else "核显")
                  for g in hw.get("gpus", [])) or "无"
    ))
    print("  并发轮次     : %s" % rounds_cfg)
    print("  硬件加速策略 : %s" % args.hwaccel)
    print("  压测阶段     : %s (同步屏障对齐=%s)" % (", ".join(stages), not args.no_sync_stages))
    print("  Whisper 模型 : %s" % model)
    print("  输入样本 (%d) :" % len(videos))
    for v in videos:
        pl = plans[v]
        print("    - %s (cut-plan: %s)" % (v.name, pl.relative_to(workspace) if pl else "将自动合成"))

    if args.dry_run:
        print("\n[dry-run] 检查完成，未启动压测任务。")
        return 0

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else workspace / "benchmark_runs" / ("bench-" + ts)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    monitor = ResourceMonitor(
        out_dir=out_dir,
        interval=args.interval,
        root_pids=[os.getpid()],
        watch_dir=work_dir,
        meta={
            "mode": "benchmark",
            "concurrency": max(rounds_cfg),
            "concurrency_rounds": rounds_cfg,
            "hwaccel": args.hwaccel,
            "stages": stages,
            "sync_stages": not args.no_sync_stages,
            "model": model,
            "skill_dir": str(skill_dir),
            "hardware": hw,
        },
    )

    bench_results: Dict[str, Any] = {
        "hwaccel": args.hwaccel,
        "stages": stages,
        "sync_stages": not args.no_sync_stages,
        "model": model,
        "rounds": [],
    }

    monitor.start()
    try:
        for conc in rounds_cfg:
            round_videos = [videos[i % len(videos)] for i in range(conc)]
            print("\n>>> 开始第 %d 并发轮次 (%d 个视频)..." % (conc, conc))
            monitor.set_phase("c%d_init" % conc)
            monitor.record_event("round_start", stage="c%d" % conc, detail={"concurrency": conc})

            barriers: Dict[str, Optional[threading.Barrier]] = {}
            for st in stages:
                barriers[st] = (
                    threading.Barrier(conc) if (not args.no_sync_stages and conc > 1) else None
                )

            t0 = time.monotonic()
            workers_out: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(
                        _run_worker,
                        i, conc, v, plans[v], work_dir, skill_dir,
                        stages, args.hwaccel, model, barriers, monitor,
                    )
                    for i, v in enumerate(round_videos)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    workers_out.append(fut.result())
            wall_s = round(time.monotonic() - t0, 2)
            workers_out.sort(key=lambda x: x["worker"])
            ok_cnt = sum(1 for w in workers_out if w["ok"])
            print("<<< 完成 %d 并发轮次: 耗时 %.2fs | 成功 %d/%d" % (conc, wall_s, ok_cnt, conc))

            bench_results["rounds"].append({
                "concurrency": conc,
                "wall_s": wall_s,
                "workers": workers_out,
            })
            monitor.record_event("round_end", stage="c%d" % conc,
                                 detail={"wall_s": wall_s, "ok": ok_cnt, "total": conc})

            # Wait briefly so final watch_dir size & trailing samples flush cleanly
            monitor.set_phase("cooldown")
            time.sleep(max(2.2, args.interval * 2))
            if not args.keep_artifacts:
                shutil.rmtree(work_dir, ignore_errors=True)
                work_dir.mkdir(parents=True, exist_ok=True)
    finally:
        monitor.stop()
        if not args.keep_artifacts:
            shutil.rmtree(work_dir, ignore_errors=True)

    (out_dir / "benchmark_results.json").write_text(
        json.dumps(bench_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = report_gen.generate_all(out_dir)
    ov = summary.get("overall", {})

    print("\n================ 压测与监控完成 ================")
    print("  报告文件 : %s" % (out_dir / "report.md"))
    print("  曲线图表 : %s" % (out_dir / "charts.png"))
    print("  原始数据 : %s" % (out_dir / "metrics.csv"))
    print("  整机 CPU Peak    : %s%%" % ov.get("cpu_total_pct", {}).get("peak"))
    print("  任务等效核 Peak  : %s 核" % ov.get("proc_cpu_cores", {}).get("peak"))
    print("  任务内存 Peak    : %s MB" % ov.get("proc_rss_mb", {}).get("peak"))
    print("  GPU 利用率 Peak  : %s%%" % ov.get("gpu_util_pct", {}).get("peak"))
    print("  显存 Peak        : %s MB" % ov.get("gpu_vram_used_mb", {}).get("peak"))
    print("  磁盘写入 Peak    : %s MB/s" % ov.get("disk_write_mb_s", {}).get("peak"))
    print("================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
