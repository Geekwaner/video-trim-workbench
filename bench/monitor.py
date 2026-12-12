#!/usr/bin/env python3
"""High-frequency resource monitor for remove-commerce-overlays workloads.

Supports two usage modes:
  1. Standalone passive watch (while running the real Skill / manual jobs):
       python bench/monitor.py --out benchmark_runs/watch --interval 0.5 --watch-dir output
     Press Ctrl+C to stop and automatically generate summary.json / report.md / charts.png.
  2. Embedded in run_benchmark.py via the `ResourceMonitor` class with stage event markers.

GPU monitoring automatically selects the best backend:
  - NVIDIA GPUs (Windows & Linux): `nvidia-smi` (GPU%, NVENC%, NVDEC%, VRAM, Temp, Power)
  - Windows non-NVIDIA / fallback (Intel Arc, AMD, etc.): native Windows PDH (`pdh.dll`)
    via ctypes (zero subprocess overhead, dynamically tracks newly spawned ffmpeg PIDs).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import psutil

# Optional link to skill GPU detector for consistent hardware metadata
DEFAULT_SKILL_DIR = Path.home() / ".gemini" / "config" / "skills" / "remove-commerce-overlays"


def detect_hardware_snapshot(skill_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Capture static host CPU / RAM / GPU / FFmpeg info for the report header."""
    vm = psutil.virtual_memory()
    info: Dict[str, Any] = {
        "hostname": platform.node(),
        "os": "%s %s" % (platform.system(), platform.release()),
        "python": sys.version.split()[0],
        "cpu_physical_cores": psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_model": platform.processor() or "unknown",
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "gpus": [],
        "discrete_gpus": [],
        "ffmpeg": shutil.which("ffmpeg") or "MISSING",
    }
    # Better CPU brand string on Windows
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                name = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
                if name:
                    info["cpu_model"] = name
        except Exception:
            pass

    sdir = skill_dir or DEFAULT_SKILL_DIR
    scripts_dir = sdir / "scripts"
    if (scripts_dir / "_runtime.py").is_file():
        prev = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            import _runtime  # type: ignore
            gpus = _runtime.detect_gpus()
            info["gpus"] = gpus
            info["discrete_gpus"] = [g["name"] for g in gpus if g.get("discrete")]
        except Exception:
            pass
        finally:
            sys.dont_write_bytecode = prev
    return info


# ---------- GPU Samplers ----------

class _NvidiaSmiSampler:
    """NVIDIA GPU sampler (works on Windows & Linux discrete NVIDIA cards)."""

    def __init__(self) -> None:
        self.smi = shutil.which("nvidia-smi")
        self.available = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest: Dict[str, Any] = {}
        self._thread: Optional[threading.Thread] = None
        if self.smi:
            sample = self._query_once()
            if sample is not None:
                self._latest = sample
                self.available = True

    def start(self, interval: float = 0.5) -> None:
        if not self.available:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(max(0.5, interval),), daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _query_once(self) -> Optional[Dict[str, Any]]:
        if not self.smi:
            return None
        try:
            r = subprocess.run(
                [
                    self.smi,
                    "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, errors="replace", timeout=3,
            )
            if r.returncode != 0 or not r.stdout.strip():
                return None
            gpu_utils, mem_used, mem_tot, temps, powers = [], 0.0, 0.0, [], 0.0
            for line in r.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                def fnum(s: str) -> float:
                    try:
                        return float(s)
                    except Exception:
                        return 0.0
                gpu_utils.append(fnum(parts[0]))
                mem_used += fnum(parts[2])
                mem_tot += fnum(parts[3])
                if len(parts) > 4:
                    temps.append(fnum(parts[4]))
                if len(parts) > 5:
                    powers += fnum(parts[5])
            if not gpu_utils:
                return None

            enc_pct = 0.0
            dec_pct = 0.0
            # Query NVENC / NVDEC utilization via `nvidia-smi dmon -s u -c 1`
            try:
                rd = subprocess.run(
                    [self.smi, "dmon", "-s", "u", "-c", "1"],
                    capture_output=True, text=True, errors="replace", timeout=2,
                )
                if rd.returncode == 0:
                    encs, decs = [], []
                    for ln in rd.stdout.splitlines():
                        ln = ln.strip()
                        if not ln or ln.startswith("#"):
                            continue
                        cols = ln.split()
                        # Columns: gpu sm mem enc dec [jpg ofa]
                        if len(cols) >= 5:
                            try:
                                encs.append(float(cols[3]))
                                decs.append(float(cols[4]))
                            except Exception:
                                pass
                    if encs:
                        enc_pct = max(encs)
                    if decs:
                        dec_pct = max(decs)
            except Exception:
                pass

            return {
                "gpu_backend": "nvidia-smi",
                "gpu_util_pct": round(max(gpu_utils), 2),
                "gpu_video_enc_pct": round(enc_pct, 2),
                "gpu_video_dec_pct": round(dec_pct, 2),
                "gpu_vram_used_mb": round(mem_used, 1),
                "gpu_vram_total_mb": round(mem_tot, 1),
                "gpu_shared_mb": 0.0,
                "gpu_temp_c": round(max(temps), 1) if temps else None,
                "gpu_power_w": round(powers, 1) if powers else None,
            }
        except Exception:
            return None

    def _loop(self, interval: float) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            sample = self._query_once()
            if sample is not None:
                with self._lock:
                    self._latest = sample
            dt_s = time.monotonic() - t0
            self._stop.wait(max(0.05, interval - dt_s))

    def read(self, target_pids: Optional[Set[int]] = None) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._latest)
        out.setdefault("gpu_proc_util_pct", None)
        return out


class _WindowsPdhGpuSampler:
    """Native Windows PDH GPU sampler via ctypes (zero subprocess per tick)."""

    PDH_FMT_DOUBLE = 0x00000200
    _PID_RE = re.compile(r"pid_(\d+)_", re.I)

    def __init__(self) -> None:
        self.available = False
        self._pdh = None
        self._query = None
        self._c_eng = None
        self._c_ded = None
        self._c_shr = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            class PDH_FMT_COUNTERVALUE(ctypes.Structure):
                _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]

            class PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
                _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", PDH_FMT_COUNTERVALUE)]

            self._ctypes = ctypes
            self._wintypes = wintypes
            self._item_cls = PDH_FMT_COUNTERVALUE_ITEM_W
            pdh = ctypes.windll.pdh
            q = wintypes.HANDLE()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)) != 0:
                return
            c_eng = wintypes.HANDLE()
            c_ded = wintypes.HANDLE()
            c_shr = wintypes.HANDLE()
            rc1 = pdh.PdhAddEnglishCounterW(
                q, r"\GPU Engine(*)\Utilization Percentage", 0, ctypes.byref(c_eng)
            )
            rc2 = pdh.PdhAddEnglishCounterW(
                q, r"\GPU Adapter Memory(*)\Dedicated Usage", 0, ctypes.byref(c_ded)
            )
            rc3 = pdh.PdhAddEnglishCounterW(
                q, r"\GPU Adapter Memory(*)\Shared Usage", 0, ctypes.byref(c_shr)
            )
            if rc1 != 0:
                pdh.PdhCloseQuery(q)
                return
            pdh.PdhCollectQueryData(q)
            self._pdh = pdh
            self._query = q
            self._c_eng = c_eng
            self._c_ded = c_ded if rc2 == 0 else None
            self._c_shr = c_shr if rc3 == 0 else None
            self.available = True
        except Exception:
            self.available = False

    def start(self, interval: float = 0.5) -> None:
        pass

    def stop(self) -> None:
        if self._pdh and self._query:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self._query = None

    def _read_array(self, counter_handle) -> List[Tuple[str, float]]:
        if not counter_handle or not self._pdh:
            return []
        ct = self._ctypes
        wt = self._wintypes
        buf_size = wt.DWORD(0)
        item_cnt = wt.DWORD(0)
        self._pdh.PdhGetFormattedCounterArrayW(
            counter_handle, self.PDH_FMT_DOUBLE,
            ct.byref(buf_size), ct.byref(item_cnt), None,
        )
        if buf_size.value == 0:
            return []
        buf = (ct.c_byte * buf_size.value)()
        rc = self._pdh.PdhGetFormattedCounterArrayW(
            counter_handle, self.PDH_FMT_DOUBLE,
            ct.byref(buf_size), ct.byref(item_cnt), ct.byref(buf),
        )
        if rc != 0:
            return []
        items = ct.cast(buf, ct.POINTER(self._item_cls))
        res: List[Tuple[str, float]] = []
        for i in range(item_cnt.value):
            it = items[i]
            if it.FmtValue.CStatus == 0:
                res.append((it.szName or "", float(it.FmtValue.doubleValue)))
        return res

    def read(self, target_pids: Optional[Set[int]] = None) -> Dict[str, Any]:
        if not self.available or not self._pdh or not self._query:
            return {}
        try:
            self._pdh.PdhCollectQueryData(self._query)
        except Exception:
            return {}

        eng_totals: Dict[str, float] = {}
        proc_eng_totals: Dict[str, float] = {}
        for name, val in self._read_array(self._c_eng):
            if val <= 0.0:
                continue
            # Group by (luid, eng_id, engtype) so each physical engine caps at 100%
            eng_key = name.split("luid_", 1)[-1] if "luid_" in name else name
            eng_totals[eng_key] = eng_totals.get(eng_key, 0.0) + val
            if target_pids:
                m = self._PID_RE.search(name)
                if m and int(m.group(1)) in target_pids:
                    proc_eng_totals[eng_key] = proc_eng_totals.get(eng_key, 0.0) + val

        overall = min(100.0, max(eng_totals.values())) if eng_totals else 0.0
        proc_util = min(100.0, max(proc_eng_totals.values())) if proc_eng_totals else 0.0

        enc_vals = [v for k, v in eng_totals.items()
                    if ("videoencode" in k.lower() or "videoprocessing" in k.lower())]
        dec_vals = [v for k, v in eng_totals.items() if "videodecode" in k.lower()]

        ded_bytes = sum(v for _, v in self._read_array(self._c_ded)) if self._c_ded else 0.0
        shr_bytes = sum(v for _, v in self._read_array(self._c_shr)) if self._c_shr else 0.0

        return {
            "gpu_backend": "windows-pdh",
            "gpu_util_pct": round(overall, 2),
            "gpu_proc_util_pct": round(proc_util, 2),
            "gpu_video_enc_pct": round(min(100.0, max(enc_vals)) if enc_vals else 0.0, 2),
            "gpu_video_dec_pct": round(min(100.0, max(dec_vals)) if dec_vals else 0.0, 2),
            "gpu_vram_used_mb": round(ded_bytes / (1024 ** 2), 1),
            "gpu_vram_total_mb": None,
            "gpu_shared_mb": round(shr_bytes / (1024 ** 2), 1),
            "gpu_temp_c": None,
            "gpu_power_w": None,
        }


def create_gpu_sampler():
    nv = _NvidiaSmiSampler()
    if nv.available:
        return nv
    pdh = _WindowsPdhGpuSampler()
    if pdh.available:
        return pdh
    return None


# ---------- Directory Size Helper ----------

def dir_size_mb(path: Optional[Path]) -> float:
    if not path or not path.exists():
        return 0.0
    total = 0
    stack = [str(path)]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                    except OSError:
                        pass
        except OSError:
            pass
    return round(total / (1024 ** 2), 2)


# ---------- Core ResourceMonitor ----------

METRIC_COLUMNS = [
    "timestamp",
    "elapsed_s",
    "phase",
    "cpu_total_pct",
    "cpu_max_core_pct",
    "proc_cpu_pct_machine",
    "proc_cpu_cores",
    "ram_used_gb",
    "ram_total_gb",
    "ram_pct",
    "proc_rss_mb",
    "gpu_backend",
    "gpu_util_pct",
    "gpu_proc_util_pct",
    "gpu_video_enc_pct",
    "gpu_video_dec_pct",
    "gpu_vram_used_mb",
    "gpu_vram_total_mb",
    "gpu_shared_mb",
    "gpu_temp_c",
    "gpu_power_w",
    "disk_read_mb_s",
    "disk_write_mb_s",
    "active_ffmpeg_count",
    "active_python_count",
    "watch_dir_mb",
]


class ResourceMonitor:
    """Background high-frequency system + process-tree + GPU + disk monitor."""

    def __init__(
        self,
        out_dir: Path,
        interval: float = 0.5,
        root_pids: Optional[Iterable[int]] = None,
        watch_dir: Optional[Path] = None,
        passive_skill_match: bool = False,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.interval = max(0.2, float(interval))
        self.root_pids: Set[int] = set(root_pids or [])
        self.watch_dir = Path(watch_dir) if watch_dir else None
        self.passive_skill_match = passive_skill_match
        self.meta = dict(meta or {})

        self.metrics_path = self.out_dir / "metrics.csv"
        self.events_path = self.out_dir / "events.jsonl"
        self.meta_path = self.out_dir / "meta.json"

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._phase = "idle"
        self._t0 = 0.0
        self._thread: Optional[threading.Thread] = None
        self._gpu = create_gpu_sampler()
        self._proc_cache: Dict[int, psutil.Process] = {}
        self._logical_cores = psutil.cpu_count(logical=True) or 1
        self._sample_count = 0
        self._last_dir_check = 0.0
        self._last_dir_mb = 0.0

    def add_root_pid(self, pid: int) -> None:
        with self._lock:
            self.root_pids.add(int(pid))

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def record_event(
        self,
        kind: str,
        stage: str = "",
        worker: str = "",
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.monotonic()
        elapsed = round(now - self._t0, 3) if self._t0 else 0.0
        evt = {
            "timestamp": dt.datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_s": elapsed,
            "kind": kind,
            "stage": stage,
            "worker": worker,
            "detail": detail or {},
        }
        line = json.dumps(evt, ensure_ascii=False)
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def _collect_tracked_processes(self) -> Tuple[List[psutil.Process], int, int]:
        """Collect target process tree (or skill processes in passive mode)."""
        tracked: Dict[int, psutil.Process] = {}
        with self._lock:
            roots = list(self.root_pids)

        if roots:
            for rpid in roots:
                try:
                    p = self._proc_cache.get(rpid) or psutil.Process(rpid)
                    self._proc_cache[rpid] = p
                    if p.is_running():
                        tracked[p.pid] = p
                        for ch in p.children(recursive=True):
                            cp = self._proc_cache.get(ch.pid) or ch
                            self._proc_cache[ch.pid] = cp
                            tracked[cp.pid] = cp
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    self._proc_cache.pop(rpid, None)
        elif self.passive_skill_match:
            my_pid = os.getpid()
            for p in psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    pid = p.info["pid"]
                    if pid == my_pid:
                        continue
                    name = (p.info.get("name") or "").lower()
                    cmd = " ".join(p.info.get("cmdline") or []).lower()
                    is_media = name in ("ffmpeg.exe", "ffmpeg", "ffprobe.exe", "ffprobe")
                    is_skill_py = ("python" in name) and (
                        "remove-commerce-overlays" in cmd
                        or "scan.py" in cmd
                        or "cut.py" in cmd
                        or "probe.py" in cmd
                    )
                    if is_media or is_skill_py:
                        cp = self._proc_cache.get(pid) or p
                        self._proc_cache[pid] = cp
                        tracked[pid] = cp
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue

        # Prune dead cached entries
        alive_pids = set(tracked.keys())
        for pid in list(self._proc_cache.keys()):
            if pid not in alive_pids:
                self._proc_cache.pop(pid, None)

        ffmpeg_cnt = 0
        python_cnt = 0
        for p in tracked.values():
            try:
                nm = p.name().lower()
                if "ffmpeg" in nm or "ffprobe" in nm:
                    ffmpeg_cnt += 1
                elif "python" in nm:
                    python_cnt += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return list(tracked.values()), ffmpeg_cnt, python_cnt

    def start(self) -> None:
        hw = detect_hardware_snapshot()
        self.meta.setdefault("hardware", hw)
        self.meta["interval_s"] = self.interval
        self.meta["started_at"] = dt.datetime.now().isoformat(timespec="seconds")
        self.meta["gpu_backend"] = (
            "nvidia-smi" if isinstance(self._gpu, _NvidiaSmiSampler)
            else ("windows-pdh" if isinstance(self._gpu, _WindowsPdhGpuSampler) else "none")
        )
        self.meta_path.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Prime psutil CPU counters
        psutil.cpu_percent(interval=None, percpu=True)
        if self._gpu:
            self._gpu.start(self.interval)

        self._t0 = time.monotonic()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._gpu:
            self._gpu.stop()
        self.meta["ended_at"] = dt.datetime.now().isoformat(timespec="seconds")
        self.meta["samples"] = self._sample_count
        self.meta_path.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _run_loop(self) -> None:
        prev_disk = psutil.disk_io_counters()
        prev_t = time.monotonic()

        with self.metrics_path.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=METRIC_COLUMNS)
            writer.writeheader()
            fp.flush()

            # Prime tracked process CPU counters once
            procs, _, _ = self._collect_tracked_processes()
            for p in procs:
                try:
                    p.cpu_percent(interval=None)
                except Exception:
                    pass

            while not self._stop_event.is_set():
                loop_start = time.monotonic()
                self._stop_event.wait(self.interval)
                now = time.monotonic()
                dt_s = max(0.05, now - prev_t)
                prev_t = now

                per_cpu = psutil.cpu_percent(interval=None, percpu=True)
                cpu_total = round(sum(per_cpu) / len(per_cpu), 2) if per_cpu else 0.0
                cpu_max_core = round(max(per_cpu), 2) if per_cpu else 0.0

                vm = psutil.virtual_memory()
                ram_used_gb = round(vm.used / (1024 ** 3), 3)
                ram_total_gb = round(vm.total / (1024 ** 3), 3)

                procs, ffmpeg_cnt, python_cnt = self._collect_tracked_processes()
                proc_cpu_raw = 0.0
                proc_rss = 0
                tracked_pids: Set[int] = set()
                for p in procs:
                    try:
                        tracked_pids.add(p.pid)
                        proc_cpu_raw += p.cpu_percent(interval=None)
                        proc_rss += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                proc_cpu_cores = round(proc_cpu_raw / 100.0, 2)
                proc_cpu_machine = round(
                    min(100.0, proc_cpu_raw / self._logical_cores), 2
                )
                proc_rss_mb = round(proc_rss / (1024 ** 2), 2)

                # Disk I/O throughput
                cur_disk = psutil.disk_io_counters()
                r_mb_s = 0.0
                w_mb_s = 0.0
                if cur_disk and prev_disk:
                    r_mb_s = round(
                        max(0, cur_disk.read_bytes - prev_disk.read_bytes) / dt_s / (1024 ** 2), 2
                    )
                    w_mb_s = round(
                        max(0, cur_disk.write_bytes - prev_disk.write_bytes) / dt_s / (1024 ** 2), 2
                    )
                prev_disk = cur_disk

                # GPU metrics
                gpu_data = self._gpu.read(target_pids=tracked_pids) if self._gpu else {}

                # Watch directory size (checked every ~2 seconds to stay lightweight)
                if self.watch_dir and (now - self._last_dir_check >= 2.0):
                    self._last_dir_mb = dir_size_mb(self.watch_dir)
                    self._last_dir_check = now

                with self._lock:
                    phase = self._phase

                row = {
                    "timestamp": dt.datetime.now().isoformat(timespec="milliseconds"),
                    "elapsed_s": round(now - self._t0, 2),
                    "phase": phase,
                    "cpu_total_pct": cpu_total,
                    "cpu_max_core_pct": cpu_max_core,
                    "proc_cpu_pct_machine": proc_cpu_machine,
                    "proc_cpu_cores": proc_cpu_cores,
                    "ram_used_gb": ram_used_gb,
                    "ram_total_gb": ram_total_gb,
                    "ram_pct": round(vm.percent, 2),
                    "proc_rss_mb": proc_rss_mb,
                    "gpu_backend": gpu_data.get("gpu_backend", "none"),
                    "gpu_util_pct": gpu_data.get("gpu_util_pct", 0.0),
                    "gpu_proc_util_pct": gpu_data.get("gpu_proc_util_pct", ""),
                    "gpu_video_enc_pct": gpu_data.get("gpu_video_enc_pct", 0.0),
                    "gpu_video_dec_pct": gpu_data.get("gpu_video_dec_pct", 0.0),
                    "gpu_vram_used_mb": gpu_data.get("gpu_vram_used_mb", 0.0),
                    "gpu_vram_total_mb": gpu_data.get("gpu_vram_total_mb", ""),
                    "gpu_shared_mb": gpu_data.get("gpu_shared_mb", 0.0),
                    "gpu_temp_c": gpu_data.get("gpu_temp_c", ""),
                    "gpu_power_w": gpu_data.get("gpu_power_w", ""),
                    "disk_read_mb_s": r_mb_s,
                    "disk_write_mb_s": w_mb_s,
                    "active_ffmpeg_count": ffmpeg_cnt,
                    "active_python_count": python_cnt,
                    "watch_dir_mb": self._last_dir_mb if self.watch_dir else "",
                }
                writer.writerow(row)
                self._sample_count += 1
                if self._sample_count % 4 == 0:
                    fp.flush()

                # Stop automatically if all explicitly attached root PIDs exited
                if self.root_pids and not any(psutil.pid_exists(p) for p in self.root_pids):
                    break


# ---------- Standalone CLI (Mode A: Passive Watch) ----------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standalone resource monitor for remove-commerce-overlays (CPU/RAM/GPU/Disk)"
    )
    ap.add_argument(
        "--out",
        default=None,
        help="output directory (default: benchmark_runs/watch-<timestamp>)",
    )
    ap.add_argument("--interval", type=float, default=0.5, help="sampling interval in seconds (default: 0.5)")
    ap.add_argument("--duration", type=float, default=0.0, help="auto-stop after N seconds (0 = until Ctrl+C)")
    ap.add_argument("--pid", type=int, action="append", default=[], help="optional root PID(s) to track")
    ap.add_argument("--watch-dir", default="output", help="directory to track disk growth (default: output)")
    ap.add_argument("--stop-file", default=None, help="stop gracefully when this file appears")
    ap.add_argument("--no-report", action="store_true", help="skip report/chart generation on exit")
    args = ap.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else Path("benchmark_runs") / ("watch-" + ts)
    watch_dir = Path(args.watch_dir) if args.watch_dir else None

    mon = ResourceMonitor(
        out_dir=out_dir,
        interval=args.interval,
        root_pids=args.pid or None,
        watch_dir=watch_dir,
        passive_skill_match=not bool(args.pid),
        meta={"mode": "passive_watch", "watch_dir": str(watch_dir) if watch_dir else None},
    )

    stopping = threading.Event()

    def _handle_sig(signum, frame):
        stopping.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    mon.start()
    mon.set_phase("watch")
    mon.record_event("start", stage="watch")
    print("[monitor] recording started -> %s" % out_dir.resolve())
    print("[monitor] interval=%.2fs | gpu_backend=%s | watch_dir=%s" % (
        mon.interval, mon.meta.get("gpu_backend"), watch_dir))
    if args.duration > 0:
        print("[monitor] will auto-stop after %.1fs (or press Ctrl+C earlier)" % args.duration)
    else:
        print("[monitor] press Ctrl+C to stop and generate report + charts...")

    t_start = time.monotonic()
    stop_file = Path(args.stop_file) if args.stop_file else None
    try:
        while not stopping.is_set():
            time.sleep(0.25)
            if stop_file and stop_file.exists():
                print("[monitor] stop signal file detected, stopping...")
                break
            if args.duration > 0 and (time.monotonic() - t_start) >= args.duration:
                break
            if args.pid and not any(psutil.pid_exists(p) for p in args.pid):
                print("[monitor] tracked PID(s) exited, stopping...")
                break
    finally:
        mon.record_event("end", stage="watch")
        mon.stop()

    print("[monitor] stopped (%d samples) -> %s" % (mon._sample_count, mon.metrics_path))
    if not args.no_report:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import report_gen  # type: ignore
            report_gen.generate_all(out_dir)
            print("[monitor] report generated -> %s" % (out_dir / "report.md"))
            if (out_dir / "charts.png").is_file():
                print("[monitor] chart generated  -> %s" % (out_dir / "charts.png"))
        except Exception as exc:
            print("[monitor] warning: report generation failed: %s" % exc, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
