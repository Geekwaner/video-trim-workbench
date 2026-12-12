#!/usr/bin/env python3
"""Minimal local web workbench for remove-commerce-overlays monitoring & benchmarking.

Start:
    python bench/workbench.py
    python bench/workbench.py --port 8765 --no-browser

Zero external web framework dependencies (uses Python stdlib ThreadingHTTPServer + SSE).
Reuses monitor.py, run_benchmark.py, and report_gen.py directly so CLI runs and UI runs
share the exact same `benchmark_runs/<timestamp>/` storage format.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import psutil

BENCH_DIR = Path(__file__).resolve().parent
WORKSPACE = BENCH_DIR.parent
RUNS_DIR = WORKSPACE / "benchmark_runs"
HTML_PATH = BENCH_DIR / "workbench.html"

sys.path.insert(0, str(BENCH_DIR))
from monitor import (  # noqa: E402
    DEFAULT_SKILL_DIR,
    create_gpu_sampler,
    detect_hardware_snapshot,
)
import report_gen  # noqa: E402


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except Exception:
        return None


def _discover_workspace_videos() -> List[Dict[str, Any]]:
    vids = sorted(WORKSPACE.glob("*.mp4"), key=lambda p: p.name)
    out = []
    for v in vids:
        size_mb = round(v.stat().st_size / (1024 ** 2), 1)
        out_root = WORKSPACE / "output"
        has_plan = bool(
            out_root.is_dir() and list(out_root.glob("%s-*/cut-plan.json" % v.stem))
        )
        out.append({"name": v.name, "size_mb": size_mb, "has_cut_plan": has_plan})
    return out


class WorkbenchController:
    """Manages active watch/benchmark subprocess, live tailing, idle telemetry, and history."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.hardware = detect_hardware_snapshot(DEFAULT_SKILL_DIR)
        self.videos = _discover_workspace_videos()

        self.status: str = "idle"  # idle | benchmark | watch
        self._proc: Optional[subprocess.Popen] = None
        self._run_id: Optional[str] = None
        self._run_dir: Optional[Path] = None
        self._stop_file: Optional[Path] = None
        self._config: Dict[str, Any] = {}
        self._started_at: Optional[str] = None
        self._last_error: Optional[str] = None

        self._logs: Deque[str] = deque(maxlen=250)
        self._samples: Deque[Dict[str, Any]] = deque(maxlen=600)
        self._peaks: Dict[str, float] = {}
        self._workers: Dict[str, Dict[str, Any]] = {}

        # CSV / JSONL incremental tail offsets
        self._csv_pos = 0
        self._csv_header: List[str] = []
        self._evt_pos = 0

        # Lightweight idle sampler (only active when status == "idle")
        self._idle_gpu = create_gpu_sampler()
        if self._idle_gpu:
            self._idle_gpu.start(1.0)
        self._idle_prev_disk = psutil.disk_io_counters()
        self._idle_prev_t = time.monotonic()
        psutil.cpu_percent(interval=None, percpu=True)
        self._idle_latest: Dict[str, Any] = {}

        self._stop_bg = threading.Event()
        self._bg_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._bg_thread.start()

    def shutdown(self) -> None:
        self._stop_bg.set()
        if self._idle_gpu:
            self._idle_gpu.stop()

    def _reset_live_buffers(self) -> None:
        self._logs.clear()
        self._samples.clear()
        self._peaks = {
            "cpu_total_pct": 0.0,
            "proc_cpu_cores": 0.0,
            "ram_used_gb": 0.0,
            "proc_rss_mb": 0.0,
            "gpu_util_pct": 0.0,
            "gpu_video_enc_pct": 0.0,
            "gpu_video_dec_pct": 0.0,
            "gpu_vram_used_mb": 0.0,
            "disk_write_mb_s": 0.0,
            "watch_dir_mb": 0.0,
            "active_ffmpeg_count": 0.0,
        }
        self._workers = {}
        self._csv_pos = 0
        self._csv_header = []
        self._evt_pos = 0
        self._last_error = None

    def _read_stream_lines(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                txt = line.rstrip("\r\n")
                if txt:
                    with self._lock:
                        self._logs.append(txt)
        except Exception:
            pass

    def _update_peaks_locked(self, row: Dict[str, Any]) -> None:
        for k in list(self._peaks.keys()):
            v = _to_float(row.get(k))
            if v is not None and v > self._peaks[k]:
                self._peaks[k] = round(v, 2)

    def _tail_active_files_locked(self) -> None:
        if not self._run_dir:
            return
        # Tail metrics.csv
        mpath = self._run_dir / "metrics.csv"
        if mpath.is_file():
            try:
                with mpath.open("r", encoding="utf-8", errors="replace") as f:
                    if not self._csv_header:
                        hdr = f.readline()
                        if hdr.endswith("\n"):
                            self._csv_header = next(csv.reader([hdr]))
                            self._csv_pos = f.tell()
                        else:
                            return
                    else:
                        f.seek(self._csv_pos)
                    while True:
                        pos_before = f.tell()
                        line = f.readline()
                        if not line or not line.endswith("\n"):
                            f.seek(pos_before)
                            break
                        self._csv_pos = f.tell()
                        vals = next(csv.reader([line]))
                        if len(vals) != len(self._csv_header):
                            continue
                        raw = dict(zip(self._csv_header, vals))
                        parsed: Dict[str, Any] = {
                            "timestamp": raw.get("timestamp"),
                            "elapsed_s": _to_float(raw.get("elapsed_s")) or 0.0,
                            "phase": raw.get("phase") or "",
                            "gpu_backend": raw.get("gpu_backend") or "none",
                        }
                        for col in (
                            "cpu_total_pct", "cpu_max_core_pct", "proc_cpu_pct_machine",
                            "proc_cpu_cores", "ram_used_gb", "ram_total_gb", "ram_pct",
                            "proc_rss_mb", "gpu_util_pct", "gpu_proc_util_pct",
                            "gpu_video_enc_pct", "gpu_video_dec_pct", "gpu_vram_used_mb",
                            "gpu_vram_total_mb", "gpu_shared_mb", "gpu_temp_c", "gpu_power_w",
                            "disk_read_mb_s", "disk_write_mb_s", "active_ffmpeg_count",
                            "active_python_count", "watch_dir_mb",
                        ):
                            parsed[col] = _to_float(raw.get(col))
                        self._samples.append(parsed)
                        self._update_peaks_locked(parsed)
            except Exception:
                pass

        # Tail events.jsonl for worker swimlanes
        epath = self._run_dir / "events.jsonl"
        if epath.is_file():
            try:
                with epath.open("r", encoding="utf-8", errors="replace") as f:
                    f.seek(self._evt_pos)
                    while True:
                        pos_before = f.tell()
                        line = f.readline()
                        if not line or not line.endswith("\n"):
                            f.seek(pos_before)
                            break
                        self._evt_pos = f.tell()
                        try:
                            evt = json.loads(line)
                        except Exception:
                            continue
                        worker = evt.get("worker") or ""
                        if not worker:
                            continue
                        w = self._workers.setdefault(
                            worker,
                            {
                                "worker": worker,
                                "current_stage": "init",
                                "state": "running",
                                "stages": {},
                                "encoder": None,
                                "asr_device": None,
                            },
                        )
                        stage_raw = str(evt.get("stage") or "")
                        stage_short = stage_raw.split("_", 1)[-1] if "_" in stage_raw else stage_raw
                        kind = evt.get("kind")
                        detail = evt.get("detail") or {}
                        if kind == "stage_start":
                            w["current_stage"] = stage_short
                            w["stages"][stage_short] = {"status": "running", "elapsed_s": None}
                        elif kind == "stage_end":
                            rc = detail.get("rc", 0)
                            st = "done" if rc == 0 else "failed"
                            w["stages"][stage_short] = {
                                "status": st,
                                "elapsed_s": detail.get("elapsed_s"),
                            }
                            if detail.get("encoder"):
                                w["encoder"] = detail["encoder"]
                            if detail.get("asr_device"):
                                w["asr_device"] = detail["asr_device"]
                            if rc != 0:
                                w["state"] = "failed"
            except Exception:
                pass

    def _sample_idle(self) -> Dict[str, Any]:
        now = time.monotonic()
        dt_s = max(0.2, now - self._idle_prev_t)
        self._idle_prev_t = now
        per_cpu = psutil.cpu_percent(interval=None, percpu=True)
        cpu_total = round(sum(per_cpu) / len(per_cpu), 2) if per_cpu else 0.0
        vm = psutil.virtual_memory()
        cur_disk = psutil.disk_io_counters()
        r_mb, w_mb = 0.0, 0.0
        if cur_disk and self._idle_prev_disk:
            r_mb = round(max(0, cur_disk.read_bytes - self._idle_prev_disk.read_bytes) / dt_s / (1024 ** 2), 2)
            w_mb = round(max(0, cur_disk.write_bytes - self._idle_prev_disk.write_bytes) / dt_s / (1024 ** 2), 2)
        self._idle_prev_disk = cur_disk
        gpu = self._idle_gpu.read() if self._idle_gpu else {}
        return {
            "timestamp": dt.datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_s": 0.0,
            "phase": "idle",
            "cpu_total_pct": cpu_total,
            "cpu_max_core_pct": round(max(per_cpu), 2) if per_cpu else 0.0,
            "proc_cpu_pct_machine": 0.0,
            "proc_cpu_cores": 0.0,
            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_pct": round(vm.percent, 1),
            "proc_rss_mb": 0.0,
            "gpu_backend": gpu.get("gpu_backend", "none"),
            "gpu_util_pct": gpu.get("gpu_util_pct", 0.0),
            "gpu_video_enc_pct": gpu.get("gpu_video_enc_pct", 0.0),
            "gpu_video_dec_pct": gpu.get("gpu_video_dec_pct", 0.0),
            "gpu_vram_used_mb": gpu.get("gpu_vram_used_mb", 0.0),
            "gpu_vram_total_mb": gpu.get("gpu_vram_total_mb"),
            "gpu_shared_mb": gpu.get("gpu_shared_mb", 0.0),
            "gpu_temp_c": gpu.get("gpu_temp_c"),
            "gpu_power_w": gpu.get("gpu_power_w"),
            "disk_read_mb_s": r_mb,
            "disk_write_mb_s": w_mb,
            "active_ffmpeg_count": 0,
            "active_python_count": 0,
            "watch_dir_mb": None,
        }

    def _poll_loop(self) -> None:
        while not self._stop_bg.is_set():
            with self._lock:
                st = self.status
                proc = self._proc
            if st != "idle" and proc is not None:
                with self._lock:
                    self._tail_active_files_locked()
                    rc = proc.poll()
                    if rc is not None:
                        self._tail_active_files_locked()
                        # Mark finished workers as done if they did not fail
                        for w in self._workers.values():
                            if w["state"] == "running":
                                w["state"] = "done" if rc == 0 else "stopped"
                        if rc != 0 and not self._last_error:
                            self._last_error = "任务退出码 %s" % rc
                        self._logs.append("[workbench] 任务已结束 (exit=%s)" % rc)
                        self._proc = None
                        self.status = "idle"
                self._stop_bg.wait(0.45)
            else:
                snap = self._sample_idle()
                with self._lock:
                    self._idle_latest = snap
                self._stop_bg.wait(1.0)

    def start_benchmark(self, body: Dict[str, Any]) -> Tuple[bool, str, Optional[str]]:
        with self._lock:
            if self.status != "idle":
                return False, "当前已有运行中的任务，请先停止", None
            conc = str(body.get("concurrency") or "5").strip()
            hwaccel = str(body.get("hwaccel") or "discrete").strip()
            if hwaccel not in ("discrete", "auto", "cpu"):
                hwaccel = "discrete"
            stages = body.get("stages") or ["probe", "scan", "cut", "verify_scan"]
            if isinstance(stages, list):
                stages_str = ",".join(str(s).strip() for s in stages if str(s).strip())
            else:
                stages_str = str(stages)
            if not stages_str:
                return False, "请至少选择一个压测阶段", None
            sync_stages = bool(body.get("sync_stages", True))
            interval = max(0.25, min(5.0, float(body.get("interval") or 0.5)))
            keep_artifacts = bool(body.get("keep_artifacts", False))

            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = "bench-" + ts
            run_dir = RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable, "-u", str(BENCH_DIR / "run_benchmark.py"),
                "--concurrency", conc,
                "--hwaccel", hwaccel,
                "--stages", stages_str,
                "--interval", str(interval),
                "--out", str(run_dir),
            ]
            if not sync_stages:
                cmd.append("--no-sync-stages")
            if keep_artifacts:
                cmd.append("--keep-artifacts")

            self._reset_live_buffers()
            self._run_id = run_id
            self._run_dir = run_dir
            self._stop_file = None
            self._config = {
                "concurrency": conc,
                "hwaccel": hwaccel,
                "stages": stages_str.split(","),
                "sync_stages": sync_stages,
                "interval": interval,
            }
            self._started_at = dt.datetime.now().isoformat(timespec="seconds")
            self._logs.append("[workbench] 启动压测: " + " ".join(cmd))

            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                cmd, cwd=str(WORKSPACE), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            self._proc = proc
            self.status = "benchmark"
            threading.Thread(target=self._read_stream_lines, args=(proc,), daemon=True).start()
            return True, "已启动压测任务", run_id

    def start_watch(self, body: Dict[str, Any]) -> Tuple[bool, str, Optional[str]]:
        with self._lock:
            if self.status != "idle":
                return False, "当前已有运行中的任务，请先停止", None
            interval = max(0.25, min(5.0, float(body.get("interval") or 0.5)))
            watch_dir = str(body.get("watch_dir") or "output").strip()

            ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = "watch-" + ts
            run_dir = RUNS_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            stop_file = run_dir / ".stop"

            cmd = [
                sys.executable, "-u", str(BENCH_DIR / "monitor.py"),
                "--out", str(run_dir),
                "--interval", str(interval),
                "--watch-dir", watch_dir,
                "--stop-file", str(stop_file),
            ]
            self._reset_live_buffers()
            self._run_id = run_id
            self._run_dir = run_dir
            self._stop_file = stop_file
            self._config = {"interval": interval, "watch_dir": watch_dir}
            self._started_at = dt.datetime.now().isoformat(timespec="seconds")
            self._logs.append("[workbench] 启动挂机监控: " + " ".join(cmd))

            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                cmd, cwd=str(WORKSPACE), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            self._proc = proc
            self.status = "watch"
            threading.Thread(target=self._read_stream_lines, args=(proc,), daemon=True).start()
            return True, "已开始挂机监控", run_id

    def stop_active(self) -> Tuple[bool, str]:
        with self._lock:
            if self.status == "idle" or self._proc is None:
                return False, "当前没有运行中的任务"
            mode = self.status
            proc = self._proc
            stop_file = self._stop_file
            run_dir = self._run_dir
            self._logs.append("[workbench] 正在停止当前任务...")

        if mode == "watch" and stop_file is not None:
            try:
                stop_file.write_text("stop", encoding="utf-8")
                proc.wait(timeout=8)
                return True, "挂机监控已优雅停止并生成报告"
            except Exception:
                pass

        # Kill full process tree (including any ffmpeg / whisper workers) cleanly
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
            for ch in children:
                try:
                    ch.terminate()
                except Exception:
                    pass
            try:
                parent.terminate()
            except Exception:
                pass
            gone, alive = psutil.wait_procs(children + [parent], timeout=4)
            for p in alive:
                try:
                    p.kill()
                except Exception:
                    pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

        # Generate partial report if metrics were already captured
        if run_dir and (run_dir / "metrics.csv").is_file() and not (run_dir / "summary.json").is_file():
            try:
                report_gen.generate_all(run_dir)
            except Exception:
                pass
        with self._lock:
            self._last_error = "用户手动中止"
        return True, "已终止任务并清理子进程"

    def list_runs(self) -> List[Dict[str, Any]]:
        if not RUNS_DIR.is_dir():
            return []
        items: List[Dict[str, Any]] = []
        for d in sorted(RUNS_DIR.iterdir(), key=lambda p: p.name, reverse=True):
            if not d.is_dir():
                continue
            sfile = d / "summary.json"
            mfile = d / "meta.json"
            if not sfile.is_file() and not mfile.is_file():
                continue
            summary = {}
            meta = {}
            try:
                if sfile.is_file():
                    summary = json.loads(sfile.read_text(encoding="utf-8"))
                    meta = summary.get("meta") or {}
                elif mfile.is_file():
                    meta = json.loads(mfile.read_text(encoding="utf-8"))
            except Exception:
                continue
            ov = summary.get("overall") or {}
            hw = meta.get("hardware") or {}
            bench = summary.get("benchmark") or {}
            items.append({
                "run_id": d.name,
                "mode": meta.get("mode", "watch" if d.name.startswith("watch") else "benchmark"),
                "started_at": meta.get("started_at"),
                "duration_s": ov.get("duration_s"),
                "concurrency": meta.get("concurrency") or (
                    max((r.get("concurrency", 1) for r in bench.get("rounds", [])), default=None)
                ),
                "hwaccel": meta.get("hwaccel") or bench.get("hwaccel"),
                "gpu_backend": meta.get("gpu_backend"),
                "discrete_gpus": hw.get("discrete_gpus") or [],
                "cpu_logical_cores": hw.get("cpu_logical_cores"),
                "peaks": {
                    "cpu_total_pct": (ov.get("cpu_total_pct") or {}).get("peak"),
                    "proc_cpu_cores": (ov.get("proc_cpu_cores") or {}).get("peak"),
                    "proc_rss_mb": (ov.get("proc_rss_mb") or {}).get("peak"),
                    "ram_used_gb": (ov.get("ram_used_gb") or {}).get("peak"),
                    "gpu_util_pct": (ov.get("gpu_util_pct") or {}).get("peak"),
                    "gpu_video_enc_pct": (ov.get("gpu_video_enc_pct") or {}).get("peak"),
                    "gpu_vram_used_mb": (ov.get("gpu_vram_used_mb") or {}).get("peak"),
                    "disk_write_mb_s": (ov.get("disk_write_mb_s") or {}).get("peak"),
                    "watch_dir_mb": (ov.get("watch_dir_mb") or {}).get("peak"),
                },
                "has_report": (d / "report.md").is_file(),
                "has_chart": (d / "charts.png").is_file(),
                "has_csv": (d / "metrics.csv").is_file(),
            })
        return items

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        if "/" in run_id or "\\" in run_id or ".." in run_id:
            return None
        d = RUNS_DIR / run_id
        if not d.is_dir():
            return None
        sfile = d / "summary.json"
        if not sfile.is_file() and (d / "metrics.csv").is_file():
            try:
                report_gen.generate_all(d)
            except Exception:
                pass
        if not sfile.is_file():
            return None
        summary = json.loads(sfile.read_text(encoding="utf-8"))
        # Downsample metrics.csv to <= 360 points for smooth chart rendering
        series: List[Dict[str, Any]] = []
        mpath = d / "metrics.csv"
        if mpath.is_file():
            with mpath.open("r", encoding="utf-8", errors="replace") as f:
                rows = list(csv.DictReader(f))
            step = max(1, len(rows) // 360)
            for raw in rows[::step]:
                series.append({
                    "elapsed_s": _to_float(raw.get("elapsed_s")) or 0.0,
                    "phase": raw.get("phase") or "",
                    "cpu_total_pct": _to_float(raw.get("cpu_total_pct")) or 0.0,
                    "proc_cpu_pct_machine": _to_float(raw.get("proc_cpu_pct_machine")) or 0.0,
                    "proc_cpu_cores": _to_float(raw.get("proc_cpu_cores")) or 0.0,
                    "ram_used_gb": _to_float(raw.get("ram_used_gb")) or 0.0,
                    "proc_rss_mb": _to_float(raw.get("proc_rss_mb")) or 0.0,
                    "gpu_util_pct": _to_float(raw.get("gpu_util_pct")) or 0.0,
                    "gpu_video_enc_pct": _to_float(raw.get("gpu_video_enc_pct")) or 0.0,
                    "gpu_vram_used_mb": _to_float(raw.get("gpu_vram_used_mb")) or 0.0,
                    "disk_write_mb_s": _to_float(raw.get("disk_write_mb_s")) or 0.0,
                    "active_ffmpeg_count": _to_float(raw.get("active_ffmpeg_count")) or 0.0,
                })
        return {"run_id": run_id, "summary": summary, "series": series}

    def snapshot_state(self, include_history: bool = True) -> Dict[str, Any]:
        with self._lock:
            latest = self._samples[-1] if self._samples else self._idle_latest
            payload: Dict[str, Any] = {
                "status": self.status,
                "hardware": self.hardware,
                "videos": self.videos,
                "run_id": self._run_id,
                "started_at": self._started_at,
                "config": self._config,
                "last_error": self._last_error,
                "latest": latest,
                "peaks": dict(self._peaks),
                "series": list(self._samples),
                "workers": sorted(self._workers.values(), key=lambda x: x["worker"]),
                "logs": list(self._logs)[-80:],
            }
        if include_history:
            payload["history"] = self.list_runs()
        return payload


CONTROLLER: Optional[WorkbenchController] = None


class WorkbenchHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy per-request HTTP logs in console
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1024 * 64))
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self) -> None:
        assert CONTROLLER is not None
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            if not HTML_PATH.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "workbench.html not found")
                return
            data = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/state":
            self._send_json(CONTROLLER.snapshot_state(include_history=True))
            return

        if path == "/api/runs":
            self._send_json({"runs": CONTROLLER.list_runs()})
            return

        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                last_status = None
                while True:
                    snap = CONTROLLER.snapshot_state(include_history=False)
                    # Only send tail 120 samples on SSE tick; full history refreshed on status transitions
                    if snap["status"] != last_status:
                        snap["history"] = CONTROLLER.list_runs()
                        last_status = snap["status"]
                    msg = "data: " + json.dumps(snap, ensure_ascii=False) + "\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.5 if snap["status"] != "idle" else 1.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        # /api/runs/<run_id> or /api/runs/<run_id>/file/<name>
        parts = [p for p in path.split("/") if p]
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "runs":
            detail = CONTROLLER.get_run_detail(urllib.parse.unquote(parts[2]))
            if detail is None:
                self._send_json({"error": "run not found"}, status=404)
            else:
                self._send_json(detail)
            return

        if len(parts) == 5 and parts[0] == "api" and parts[1] == "runs" and parts[3] == "file":
            run_id = urllib.parse.unquote(parts[2])
            fname = urllib.parse.unquote(parts[4])
            allowed = {"report.md", "charts.png", "metrics.csv", "summary.json", "events.jsonl"}
            if "/" in run_id or "\\" in run_id or ".." in run_id or fname not in allowed:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            fpath = RUNS_DIR / run_id / fname
            if not fpath.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype, _ = mimetypes.guess_type(str(fpath))
            if fname.endswith(".md"):
                ctype = "text/markdown; charset=utf-8"
            elif fname.endswith(".csv"):
                ctype = "text/csv; charset=utf-8"
            elif fname.endswith(".json") or fname.endswith(".jsonl"):
                ctype = "application/json; charset=utf-8"
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        assert CONTROLLER is not None
        path = urllib.parse.urlparse(self.path).path
        body = self._read_json_body()

        if path == "/api/benchmark/start":
            ok, msg, rid = CONTROLLER.start_benchmark(body)
            self._send_json({"ok": ok, "message": msg, "run_id": rid}, status=200 if ok else 409)
            return

        if path == "/api/watch/start":
            ok, msg, rid = CONTROLLER.start_watch(body)
            self._send_json({"ok": ok, "message": msg, "run_id": rid}, status=200 if ok else 409)
            return

        if path == "/api/stop":
            ok, msg = CONTROLLER.stop_active()
            self._send_json({"ok": ok, "message": msg}, status=200 if ok else 409)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> int:
    global CONTROLLER
    ap = argparse.ArgumentParser(description="Local performance monitoring & benchmark workbench")
    ap.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="bind port (default: 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not auto-open browser")
    args = ap.parse_args()

    CONTROLLER = WorkbenchController()
    server = ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    url = "http://%s:%d" % (args.host, args.port)
    print("[workbench] 性能监控工作台已启动 -> %s" % url)
    print("[workbench] 按 Ctrl+C 退出服务")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[workbench] 正在关闭...")
    finally:
        CONTROLLER.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
