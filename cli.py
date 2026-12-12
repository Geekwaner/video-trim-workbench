#!/usr/bin/env python3
"""Unified CLI for the 2000/day commercial-overlay video trimming pipeline (Phase 1).

Commands:
  python cli.py check-env
  python cli.py serve-ui [--host 127.0.0.1] [--port 8788] [--no-browser] [--token SECRET]
  python cli.py selftest
  python cli.py run-video --video samples/0.mp4 [--mode auto|preview] [--grid 3x2]
  python cli.py run-batch --input-dir samples [--concurrency 4] [--mode auto|preview]
  python cli.py eval-grid --input-dir samples [--grids 1x1,2x2,3x2,4x2]
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.cut import load_settings, selftest as cut_selftest
from engines.probe import check_deps
from pipeline.asr_service import create_asr_service, resolve_asr
from pipeline.config import load_config
from pipeline.llm_client import DeepSeekClient
from pipeline.output_access import OutputDirectoryError, output_status, require_writable_output
from pipeline.runner import run_batch, run_single_video


def cmd_check_env(args) -> int:
    cfg = load_config(args.config)
    deps = check_deps()
    effective, note = resolve_asr(cfg)
    pkgs = {}
    for mod in ("httpx", "PIL", "numpy", "yaml", "funasr", "modelscope", "torch", "faster_whisper", "psutil"):
        try:
            m = __import__(mod)
            pkgs[mod] = getattr(m, "__version__", "installed")
        except Exception:
            pkgs[mod] = "MISSING"

    rep = {
        "workspace": str(ROOT),
        "workflow_ssot_exists": cfg.workflow_ssot_path.is_file(),
        "deepseek_api_key_set": bool(cfg.deepseek_api_key),
        "deepseek_base_url": cfg.deepseek_base_url,
        "deepseek_model": cfg.deepseek_model,
        "asr_backend": effective.asr_backend,
        "asr_note": note,
        "output_root": str(cfg.output_root),
        "output_access": output_status(cfg.output_root),
        "packages": pkgs,
        "media_deps": deps,
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    ready = (
        deps.get("ok")
        and rep["output_access"]["ok"]
        and rep["workflow_ssot_exists"]
        and rep["deepseek_api_key_set"]
        and pkgs["httpx"] != "MISSING"
        and pkgs["PIL"] != "MISSING"
        and (pkgs["funasr"] != "MISSING" if effective.asr_backend == "funasr" else pkgs["faster_whisper"] != "MISSING")
    )
    print("\n=> %s" % ("READY" if ready else "NOT_READY"))
    return 0 if ready else 1


def cmd_selftest(args) -> int:
    print("=== 1. engines/cut.py selftest ===")
    rc_cut = cut_selftest(load_settings())
    print("\n=== 2. tests/test_phase1.py ===")
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if (rc_cut == 0 and res.wasSuccessful()) else 1


def cmd_run_video(args) -> int:
    cfg = load_config(args.config)
    video = Path(args.video)
    if not video.is_file():
        print(json.dumps({"ok": False, "error": f"video not found: {video}"}, ensure_ascii=False))
        return 2

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else (cfg.output_root / f"{video.stem}-{ts}")
    require_writable_output(out_dir if args.out else cfg.output_root)

    async def _go():
        asr = create_asr_service(cfg)
        async with DeepSeekClient(cfg) as client:
            return await run_single_video(
                video, out_dir, cfg, client, asr,
                grid_override=args.grid,
                mode=args.mode,
                user_confirmed=args.confirm_high_removal,
                fit_1080p=True if args.fit_1080p else None,
                output_width=args.output_width if args.output_width else None,
            )

    res = asyncio.run(_go())
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    return 0 if res.qa_status in ("passed", "preview") else 1


def cmd_run_batch(args) -> int:
    cfg = load_config(args.config)
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        print(json.dumps({"ok": False, "error": f"input dir not found: {in_dir}"}, ensure_ascii=False))
        return 2
    videos = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv"))
    if not videos:
        print(json.dumps({"ok": False, "error": f"no videos found in {in_dir}"}, ensure_ascii=False))
        return 2

    require_writable_output(Path(args.out) if args.out else cfg.output_root)
    results = asyncio.run(run_batch(
        videos,
        Path(args.out) if args.out else None,
        cfg,
        concurrency=args.concurrency,
        grid_override=args.grid,
        mode=args.mode,
        user_confirmed=args.confirm_high_removal,
        fit_1080p=True if args.fit_1080p else None,
    ))
    print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    return 0


def cmd_eval_grid(args) -> int:
    from eval.benchmark_grid import run_grid_benchmark

    cfg = load_config(args.config)
    in_dir = Path(args.input_dir)
    videos = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv"))
    if not videos:
        print(json.dumps({"ok": False, "error": f"no videos found in {in_dir}"}, ensure_ascii=False))
        return 2

    grids = [g.strip() for g in args.grids.split(",") if g.strip()]
    gt_dir = Path(args.gt_dir) if args.gt_dir else (ROOT / "eval" / "ground_truth")
    require_writable_output(Path(args.out) if args.out else cfg.output_root)
    report = asyncio.run(run_grid_benchmark(
        videos, grids, cfg,
        gt_dir=gt_dir if gt_dir.is_dir() else None,
        out_dir=Path(args.out) if args.out else None,
    ))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_ui(args):
    from web_ui.server import serve
    return serve(args)


def main() -> int:
    ap = argparse.ArgumentParser(description="video-trim-workbench 2000/day batch pipeline CLI")
    ap.add_argument("--config", help="path to pipeline.yaml (default: config/pipeline.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ui = sub.add_parser("serve-ui", help="start local video workbench")
    ui.add_argument("--host", choices=("127.0.0.1", "localhost", "0.0.0.0"), default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8788)
    ui.add_argument("--token", default="")
    ui.add_argument("--no-browser", action="store_true")
    ui.set_defaults(func=cmd_ui)

    p_env = sub.add_parser("check-env", help="verify Python, FFmpeg, GPU/NVENC, FunASR, and API key")
    p_env.set_defaults(func=cmd_check_env)

    p_st = sub.add_parser("selftest", help="run pure-logic unit tests and cut.py selftest")
    p_st.set_defaults(func=cmd_selftest)

    p_one = sub.add_parser("run-video", help="process a single video")
    p_one.add_argument("--video", required=True)
    p_one.add_argument("--out")
    p_one.add_argument("--grid", help="override contact sheet grid, e.g. 1x1 / 2x2 / 3x2 / 4x2")
    p_one.add_argument("--mode", choices=["auto", "preview"], default="auto")
    p_one.add_argument("--confirm-high-removal", action="store_true")
    p_one.add_argument("--fit-1080p", action="store_true")
    p_one.add_argument("--output-width", type=int, default=0)
    p_one.set_defaults(func=cmd_run_video)

    p_bat = sub.add_parser("run-batch", help="process all videos in a directory concurrently")
    p_bat.add_argument("--input-dir", required=True)
    p_bat.add_argument("--out")
    p_bat.add_argument("--concurrency", type=int, default=4)
    p_bat.add_argument("--grid")
    p_bat.add_argument("--mode", choices=["auto", "preview"], default="auto")
    p_bat.add_argument("--confirm-high-removal", action="store_true")
    p_bat.add_argument("--fit-1080p", action="store_true")
    p_bat.set_defaults(func=cmd_run_batch)

    p_ev = sub.add_parser("eval-grid", help="benchmark 1x1 vs 2x2 vs 3x2 vs 4x2 grids on sample videos")
    p_ev.add_argument("--input-dir", required=True)
    p_ev.add_argument("--grids", default="1x1,2x2,3x2,4x2")
    p_ev.add_argument("--gt-dir")
    p_ev.add_argument("--out")
    p_ev.set_defaults(func=cmd_eval_grid)

    args = ap.parse_args()
    try:
        return args.func(args)
    except OutputDirectoryError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    sys.exit(main())
