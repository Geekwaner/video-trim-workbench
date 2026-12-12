#!/usr/bin/env python3
"""Portable runtime helpers shared by all skill scripts.

Nothing here is tied to a specific machine: paths come from this file's
location and the current user's home directory. The managed venv lives in
the user cache, NOT inside the skill folder, so the skill folder stays a
small bundle of text files that can be copied to another computer.
"""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Keep the skill folder a clean, copyable bundle: never leave __pycache__ in it.
sys.dont_write_bytecode = True

SKILL_DIR = Path(__file__).resolve().parent.parent
_default_cache = Path.home() / ".cache" / "remove-commerce-overlays"
CACHE_DIR = Path(os.environ.get("RCO_CACHE_DIR") or _default_cache)
VENV_DIR = CACHE_DIR / "venv"
ENV_JSON = CACHE_DIR / "environment.json"
REEXEC_FLAG = "RCO_SKIP_REEXEC"
HWACCEL_MODES = ("discrete", "auto", "cpu")

# Optional second ffmpeg build kept in the user cache. New ffmpeg releases bump
# the required NVENC API (ffmpeg 9.x needs 13.1 / driver 610+), so a machine with
# a perfectly good discrete GPU can fail to encode in hardware on an older
# driver. bootstrap.py --nvenc-ffmpeg drops a 7.1 build here, which only needs
# NVENC 12.2 / driver 550+ and therefore works on those machines.
NVENC_FFMPEG_DIR = CACHE_DIR / "ffmpeg-nvenc"
NVENC_FFMPEG_URL = ("https://github.com/GyanD/codexffmpeg/releases/download/"
                    "7.1/ffmpeg-7.1-essentials_build.zip")


# ---------- GPU & hardware encoder detection (stdlib only) ----------

_AMD_IGPU_RE = re.compile(
    r"(radeon(?:\(tm\))?\s+graphics\b|\b[678]\d{2}m\b|\b80[56]0s\b|"
    r"\bvega\s*\d+\b|\bvega\s+graphics\b|\brenoir\b|\bcezanne\b|"
    r"\brembrandt\b|\bphoenix\b|\bhawk\s+point\b|\bstrix\b)",
    re.I,
)
_AMD_DGPU_RE = re.compile(
    r"(\brx\s*\d|\bradeon\s+pro\b|\binstinct\b|\bfirepro\b|"
    r"\bradeon\s+vii\b|\br[79]\s*\d|\bhd\s*\d{4}\b)",
    re.I,
)
_INTEL_DGPU_RE = re.compile(
    r"(\barc(?:\(tm\))?\s+(?:pro\s+)?(?:a310|a350m|a370m|a380|"
    r"a530m|a550m|a570m|a580|a730m|a750|a770m?|b570|b580|b770|"
    r"a30m|a40|a50|a60|b50|b60)\b|\biris\s+xe\s+max\b|\bdg1\b)",
    re.I,
)


def _classify_gpu(name, vendor, vram_mb=None):
    """Return True if the GPU is a discrete graphics card."""
    v = (vendor or "").lower()
    n = name or ""
    if v == "nvidia":
        return True
    if v == "amd":
        if _AMD_IGPU_RE.search(n):
            return False
        if _AMD_DGPU_RE.search(n):
            return True
        return vram_mb is not None and vram_mb >= 3072
    if v == "intel":
        if _INTEL_DGPU_RE.search(n):
            return True
        return vram_mb is not None and vram_mb >= 3584
    return False


def _vendor_from_text(text):
    t = (text or "").lower()
    if "ven_10de" in t or "0x10de" in t or "nvidia" in t:
        return "nvidia"
    if "ven_1002" in t or "0x1002" in t or "amd" in t or "radeon" in t or "advanced micro" in t:
        return "amd"
    if "ven_8086" in t or "0x8086" in t or "intel" in t:
        return "intel"
    if "apple" in t:
        return "apple"
    return "other"


def _parse_reg_vram_mb(val):
    if isinstance(val, int) and val > 0:
        return int(val // (1024 * 1024))
    if isinstance(val, (bytes, bytearray)) and len(val) in (4, 8):
        n = int.from_bytes(val, "little", signed=False)
        if n > 0:
            return int(n // (1024 * 1024))
    return None


def _detect_nvidia_smi():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        r = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=5,
        )
    except Exception:
        return []
    if r.returncode != 0:
        return []
    out = []
    for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0]:
            continue
        vram = None
        if len(parts) > 1:
            try:
                vram = int(float(parts[1]))
            except Exception:
                vram = None
        out.append({
            "name": parts[0],
            "vendor": "nvidia",
            "discrete": True,
            "vram_mb": vram,
            "source": "nvidia-smi",
        })
    return out


def _detect_windows_registry_gpus():
    if os.name != "nt":
        return []
    try:
        import winreg
    except Exception:
        return []
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    gpus = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
    except Exception:
        return []
    try:
        idx = 0
        while True:
            try:
                sub = winreg.EnumKey(root, idx)
            except OSError:
                break
            idx += 1
            if not sub.isdigit():
                continue
            try:
                k = winreg.OpenKey(root, sub)
            except OSError:
                continue
            try:
                def qval(vname):
                    try:
                        return winreg.QueryValueEx(k, vname)[0]
                    except OSError:
                        return None

                match_id = str(qval("MatchingDeviceId") or "")
                # Ignore virtual / remote display drivers (only real PCI GPUs)
                if not match_id.lower().startswith("pci\\ven_"):
                    continue
                name = str(qval("DriverDesc") or qval("HardwareInformation.AdapterString") or "").strip()
                if not name:
                    continue
                vendor = _vendor_from_text(match_id + " " + name)
                qw_vram = _parse_reg_vram_mb(qval("HardwareInformation.qwMemorySize"))
                vram_mb = qw_vram
                # Only trust 32-bit MemorySize if it is not the 2GB-1 iGPU sentinel
                if vram_mb is None:
                    m32 = qval("HardwareInformation.MemorySize")
                    parsed = _parse_reg_vram_mb(m32)
                    if parsed and parsed < 2047:
                        vram_mb = parsed
                gpus.append({
                    "name": name,
                    "vendor": vendor,
                    "discrete": _classify_gpu(name, vendor, vram_mb),
                    "vram_mb": vram_mb,
                    "source": "winreg",
                })
            finally:
                winreg.CloseKey(k)
    finally:
        winreg.CloseKey(root)
    return gpus


def _detect_linux_gpus():
    if platform.system() != "Linux":
        return []
    gpus = []
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        lspci_map = {}
        if shutil.which("lspci"):
            try:
                r = subprocess.run(["lspci", "-nn"], capture_output=True, text=True,
                                   errors="replace", timeout=5)
                for line in r.stdout.splitlines():
                    m = re.match(r"^([0-9a-f:.]+)\s+.*?:\s*(.+)$", line, re.I)
                    if m:
                        lspci_map[m.group(1).lower()] = m.group(2).strip()
            except Exception:
                pass
        for card in sorted(drm.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            dev = card / "device"
            vfile = dev / "vendor"
            if not vfile.is_file():
                continue
            try:
                vid = vfile.read_text(encoding="utf-8").strip().lower()
            except Exception:
                continue
            vendor = _vendor_from_text(vid)
            vram_mb = None
            vram_file = dev / "mem_info_vram_total"
            if vram_file.is_file():
                try:
                    vram_mb = int(vram_file.read_text(encoding="utf-8").strip()) // (1024 * 1024)
                except Exception:
                    pass
            pci_slot = ""
            try:
                pci_slot = dev.resolve().name.lower()
            except Exception:
                pass
            short_slot = pci_slot.split(":", 1)[-1] if pci_slot.count(":") == 2 else pci_slot
            name = lspci_map.get(pci_slot) or lspci_map.get(short_slot) or ("%s GPU (%s)" % (vendor.upper(), card.name))
            gpus.append({
                "name": name,
                "vendor": vendor,
                "discrete": _classify_gpu(name, vendor, vram_mb),
                "vram_mb": vram_mb,
                "source": "sysfs",
            })
    return gpus


def _detect_macos_gpus():
    if platform.system() != "Darwin":
        return []
    try:
        r = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True, text=True, errors="replace", timeout=8,
        )
        if r.returncode != 0:
            return []
        data = json.loads(r.stdout)
    except Exception:
        return []
    gpus = []
    for item in data.get("SPDisplaysDataType", []) or []:
        name = str(item.get("sppci_model") or item.get("_name") or "").strip()
        if not name:
            continue
        vendor = _vendor_from_text(str(item.get("spdisplays_vendor") or "") + " " + name)
        bus = str(item.get("sppci_bus") or "").lower()
        discrete = False if vendor == "apple" else (
            "pcie" in bus or _classify_gpu(name, vendor)
        )
        gpus.append({
            "name": name,
            "vendor": vendor,
            "discrete": discrete,
            "vram_mb": None,
            "source": "system_profiler",
        })
    return gpus


def detect_gpus():
    """Detect installed physical GPUs and tag whether each is discrete."""
    gpus = []
    seen = set()

    def add(item):
        key = (item["vendor"], item["name"].lower())
        if key not in seen:
            seen.add(key)
            gpus.append(item)

    for g in _detect_nvidia_smi():
        add(g)
    sysname = platform.system()
    if sysname == "Windows":
        for g in _detect_windows_registry_gpus():
            # Skip duplicate NVIDIA entries already reported with exact VRAM by nvidia-smi
            if g["vendor"] == "nvidia" and any(x["vendor"] == "nvidia" and x["source"] == "nvidia-smi" for x in gpus):
                continue
            add(g)
    elif sysname == "Linux":
        for g in _detect_linux_gpus():
            if g["vendor"] == "nvidia" and any(x["vendor"] == "nvidia" and x["source"] == "nvidia-smi" for x in gpus):
                continue
            add(g)
    elif sysname == "Darwin":
        for g in _detect_macos_gpus():
            add(g)
    return gpus


def _ffprobe_next_to(ffmpeg_bin):
    """ffprobe shipped in the same bin/ directory as a given ffmpeg (or PATH)."""
    p = Path(ffmpeg_bin)
    if p.parent.name == "bin" or p.suffix.lower() == ".exe":
        cand = p.with_name("ffprobe" + p.suffix)
        if cand.is_file():
            return str(cand)
    return shutil.which("ffprobe") or "ffprobe"


def ffmpeg_candidates():
    """Ordered ffmpeg builds to try, best hardware support first.

    1. RCO_FFMPEG env var (explicit user override)
    2. cached NVENC-friendly build from bootstrap.py --nvenc-ffmpeg
    3. whatever ffmpeg is on PATH
    """
    out, seen = [], set()

    def add(binary, source):
        if not binary:
            return
        rp = str(Path(binary).resolve()) if Path(binary).is_file() else binary
        key = rp.lower()
        if key in seen:
            return
        if Path(binary).is_file() or (binary == "ffmpeg" and shutil.which("ffmpeg")):
            seen.add(key)
            out.append({"ffmpeg": rp if Path(binary).is_file() else (shutil.which("ffmpeg") or "ffmpeg"),
                        "source": source})

    add(os.environ.get("RCO_FFMPEG"), "env:RCO_FFMPEG")
    if NVENC_FFMPEG_DIR.is_dir():
        direct = NVENC_FFMPEG_DIR / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if direct.is_file():
            add(str(direct), "cache:nvenc-build")
        else:
            pattern = "*/bin/ffmpeg.exe" if os.name == "nt" else "*/bin/ffmpeg"
            for hit in sorted(NVENC_FFMPEG_DIR.glob(pattern)):
                add(str(hit), "cache:nvenc-build")
    add(shutil.which("ffmpeg"), "path")

    for c in out:
        c["ffprobe"] = _ffprobe_next_to(c["ffmpeg"])
    return out


def resolve_ffmpeg_pair():
    """Return (ffmpeg_path, ffprobe_path, source) honoring RCO_FFMPEG -> cache -> PATH."""
    cands = ffmpeg_candidates()
    if cands:
        top = cands[0]
        return top["ffmpeg"], top["ffprobe"], top["source"]
    return shutil.which("ffmpeg") or "ffmpeg", shutil.which("ffprobe") or "ffprobe", "fallback"


class NvencSlotLock:
    """Cross-process file-lock slot pool to cap concurrent NVENC sessions.

    Prevents concurrent render workers from colliding on consumer GPU NVENC
    session limits (e.g. 8 sessions) and silently falling back to slow libx264.
    """

    def __init__(self, max_slots=8, lock_dir=None, poll_sec=0.25, wait_timeout_sec=300.0):
        self.max_slots = max(1, int(max_slots))
        self.lock_dir = Path(lock_dir) if lock_dir else (CACHE_DIR / "nvenc_slots")
        self.poll_sec = float(poll_sec)
        self.wait_timeout_sec = float(wait_timeout_sec)
        self._fh = None
        self._slot_id = None

    @staticmethod
    def _try_lock_file(fh):
        if os.name == "nt":
            import msvcrt
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                return False
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError:
                return False

    @staticmethod
    def _unlock_file(fh):
        if os.name == "nt":
            import msvcrt
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass

    def acquire(self):
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.wait_timeout_sec
        while True:
            denied = []
            for slot in range(self.max_slots):
                lock_path = self.lock_dir / ("slot_%02d.lock" % slot)
                fh = None
                try:
                    fh = open(lock_path, "a+b")
                    if fh.tell() == 0:
                        fh.write(b"0")
                        fh.flush()
                    if self._try_lock_file(fh):
                        self._fh = fh
                        self._slot_id = slot
                        return slot
                except PermissionError as exc:
                    denied.append(exc)
                except OSError:
                    pass
                if fh is not None:
                    try:
                        fh.close()
                    except OSError:
                        pass
            if len(denied) == self.max_slots:
                raise denied[0]
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Timed out waiting for NVENC slot (%d slots busy for %.1fs)"
                    % (self.max_slots, self.wait_timeout_sec)
                )
            time.sleep(self.poll_sec)

    def release(self):
        if self._fh is not None:
            self._unlock_file(self._fh)
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
            self._slot_id = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


def _nvenc_diag(text):
    """Extract the NVENC API mismatch details from ffmpeg stderr, if present."""
    t = text or ""
    diag = {"nvenc_loaded": None, "nvenc_required": None, "nvenc_found": None,
            "min_driver": None}
    m = re.search(r"Loaded Nvenc version\s+([\d.]+)", t)
    if m:
        diag["nvenc_loaded"] = m.group(1)
    m = re.search(r"Required:\s*([\d.]+)\s*Found:\s*([\d.]+)", t)
    if m:
        diag["nvenc_required"], diag["nvenc_found"] = m.group(1), m.group(2)
    m = re.search(r"minimum required Nvidia driver for nvenc is\s*([\d.]+)", t)
    if m:
        diag["min_driver"] = m.group(1)
    return diag


def _ffmpeg_available_encoders(binary="ffmpeg"):
    if not shutil.which(binary) and not Path(binary).is_file():
        return set()
    try:
        r = subprocess.run(
            [binary, "-hide_banner", "-encoders"],
            capture_output=True, text=True, errors="replace", timeout=8,
        )
    except Exception:
        return set()
    encs = set()
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*[V.][F.][S.][X.][B.][D.]\s+([a-zA-Z0-9_]+)\s+", line)
        if m:
            encs.add(m.group(1))
    return encs


def _map_nvenc_preset(preset):
    p = str(preset or "medium").lower()
    if re.fullmatch(r"p[1-7]", p):
        return p
    return {
        "ultrafast": "p1", "superfast": "p2", "veryfast": "p2",
        "faster": "p3", "fast": "p3", "medium": "p4",
        "slow": "p5", "slower": "p6", "veryslow": "p7",
    }.get(p, "p4")


def _map_amf_quality(preset):
    p = str(preset or "medium").lower()
    if p in ("speed", "balanced", "quality"):
        return p
    if p in ("ultrafast", "superfast", "veryfast", "faster", "fast"):
        return "speed"
    if p in ("slow", "slower", "veryslow"):
        return "quality"
    return "balanced"


def _map_qsv_preset(preset):
    p = str(preset or "medium").lower()
    if p in ("veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"):
        return p
    if p in ("ultrafast", "superfast"):
        return "veryfast"
    return "medium"


def build_video_encode_spec(codec, enc_settings=None, vaapi_device=None):
    """Build input_args + video_args for a given H.264 encoder codec."""
    enc = enc_settings or {}
    crf = int(enc.get("crf", 18))
    preset = str(enc.get("preset", "medium"))
    pix_fmt = str(enc.get("pix_fmt", "yuv420p"))
    profile = str(enc.get("profile", "high"))

    if codec == "h264_nvenc":
        # NVENC's -cq is not comparable to x264's -crf: the same number yields a
        # noticeably bigger file. crf_by_encoder lets the spec keep the x264
        # default while giving NVENC its own (higher) quality level.
        nv_cq = int((enc.get("crf_by_encoder") or {}).get("h264_nvenc", crf))
        return {
            "codec": "h264_nvenc",
            "hardware": True,
            "vendor": "nvidia",
            "input_args": [],
            "video_args": [
                "-c:v", "h264_nvenc",
                "-rc", "vbr", "-cq", str(nv_cq), "-b:v", "0",
                "-preset", _map_nvenc_preset(preset),
                "-pix_fmt", pix_fmt,
                "-profile:v", profile,
            ],
        }
    if codec == "h264_amf":
        return {
            "codec": "h264_amf",
            "hardware": True,
            "vendor": "amd",
            "input_args": [],
            "video_args": [
                "-c:v", "h264_amf",
                "-rc", "qvbr", "-qvbr_quality_level", str(crf),
                "-quality", _map_amf_quality(preset),
                "-pix_fmt", pix_fmt,
                "-profile:v", profile,
            ],
        }
    if codec == "h264_amf_cqp":
        return {
            "codec": "h264_amf",
            "hardware": True,
            "vendor": "amd",
            "input_args": [],
            "video_args": [
                "-c:v", "h264_amf",
                "-rc", "cqp", "-qp_i", str(crf), "-qp_p", str(crf), "-qp_b", str(crf),
                "-quality", _map_amf_quality(preset),
                "-pix_fmt", pix_fmt,
                "-profile:v", profile,
            ],
        }
    if codec == "h264_qsv":
        return {
            "codec": "h264_qsv",
            "hardware": True,
            "vendor": "intel",
            "input_args": [],
            "video_args": [
                "-c:v", "h264_qsv",
                "-global_quality", str(crf),
                "-preset", _map_qsv_preset(preset),
                "-pix_fmt", "nv12",
                "-profile:v", profile,
            ],
        }
    if codec == "h264_videotoolbox":
        vt_q = max(1, min(100, int(round(100 - crf * 2))))
        return {
            "codec": "h264_videotoolbox",
            "hardware": True,
            "vendor": "apple",
            "input_args": [],
            "video_args": [
                "-c:v", "h264_videotoolbox",
                "-q:v", str(vt_q),
                "-pix_fmt", pix_fmt,
                "-profile:v", profile,
            ],
        }
    if codec == "h264_vaapi":
        dev = vaapi_device or "/dev/dri/renderD128"
        return {
            "codec": "h264_vaapi",
            "hardware": True,
            "vendor": "vaapi",
            "input_args": ["-vaapi_device", dev],
            "video_args": [
                "-vf", "format=nv12,hwupload",
                "-c:v", "h264_vaapi",
                "-qp", str(crf),
                "-profile:v", profile,
            ],
        }
    # Default CPU software encoder (libx264)
    return {
        "codec": str(enc.get("video_codec", "libx264")),
        "hardware": False,
        "vendor": "cpu",
        "input_args": [],
        "video_args": [
            "-c:v", str(enc.get("video_codec", "libx264")),
            "-crf", str(crf),
            "-preset", preset,
            "-pix_fmt", pix_fmt,
            "-profile:v", profile,
        ],
    }


def _probe_encoder_spec(spec, binary="ffmpeg"):
    """Run a tiny 3-frame null encode to confirm the hardware encoder really works."""
    if not shutil.which(binary) and not Path(binary).is_file():
        return False, "ffmpeg not found", {}
    cmd = [
        binary, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        *spec["input_args"],
        "-f", "lavfi", "-i", "testsrc=duration=0.12:size=320x240:rate=25",
        "-frames:v", "3",
        *spec["video_args"],
        "-f", "null", "-",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=12)
        if r.returncode == 0:
            return True, "ok", {}
        err = (r.stderr or r.stdout).strip()
        return False, err[-400:], _nvenc_diag(err)
    except Exception as exc:
        return False, str(exc), {}


def _find_linux_vaapi_device():
    for node in sorted(Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").is_dir() else []:
        return str(node)
    return None


def _candidate_codecs_for_gpu(gpu, sysname):
    v = gpu["vendor"]
    if v == "nvidia":
        return ["h264_nvenc"]
    if v == "amd":
        if sysname == "Windows":
            return ["h264_amf", "h264_amf_cqp"]
        if sysname == "Linux":
            return ["h264_vaapi"]
        if sysname == "Darwin":
            return ["h264_videotoolbox"]
    if v == "intel":
        if sysname == "Windows":
            return ["h264_qsv"]
        if sysname == "Linux":
            return ["h264_qsv", "h264_vaapi"]
        if sysname == "Darwin":
            return ["h264_videotoolbox"]
    if v == "apple" and sysname == "Darwin":
        return ["h264_videotoolbox"]
    return []


def select_video_encoder(hwaccel_mode=None, enc_settings=None, gpus=None, probe=True):
    """Select the best H.264 encoder according to hwaccel policy.

    Modes:
      - 'discrete' (default): prefer discrete GPU encoder; fallback to CPU libx264
      - 'auto': prefer discrete GPU, then integrated GPU; fallback to CPU libx264
      - 'cpu': force CPU software encoder (libx264)
    """
    enc = enc_settings or {}
    mode = (hwaccel_mode or os.environ.get("RCO_HWACCEL")
            or enc.get("hardware_accel") or "discrete").strip().lower()
    if mode not in HWACCEL_MODES:
        mode = "discrete"

    gpus = detect_gpus() if gpus is None else list(gpus)
    discrete_gpus = [g for g in gpus if g.get("discrete")]
    integrated_gpus = [g for g in gpus if not g.get("discrete")]

    builds = ffmpeg_candidates()
    default_build = builds[-1] if builds else {"ffmpeg": "ffmpeg", "ffprobe": "ffprobe",
                                               "source": "path"}
    cpu_spec = build_video_encode_spec("libx264", enc)
    cpu_spec.update({
        "mode": mode,
        "gpu": None,
        "gpus_detected": gpus,
        "discrete_gpus": discrete_gpus,
        "reason": "forced cpu mode" if mode == "cpu" else "no usable discrete GPU; using CPU libx264",
        "probe_attempts": [],
        "ffmpeg": default_build["ffmpeg"],
        "ffprobe": default_build["ffprobe"],
        "ffmpeg_source": default_build["source"],
    })
    if mode == "cpu":
        return cpu_spec

    # Order GPUs: discrete first (NVIDIA > AMD > Intel > other), then integrated (only in 'auto')
    vendor_rank = {"nvidia": 0, "amd": 1, "intel": 2, "apple": 3, "other": 4}
    targets = sorted(discrete_gpus, key=lambda g: vendor_rank.get(g["vendor"], 9))
    if mode == "auto":
        targets += sorted(integrated_gpus, key=lambda g: vendor_rank.get(g["vendor"], 9))

    if not targets:
        if integrated_gpus and mode == "discrete":
            cpu_spec["reason"] = (
                "no discrete GPU detected (only integrated GPU found: %s); "
                "mode=discrete keeps CPU libx264 (pass --hwaccel auto to use iGPU)"
                % ", ".join(g["name"] for g in integrated_gpus)
            )
        return cpu_spec

    sysname = platform.system()
    vaapi_dev = _find_linux_vaapi_device() if sysname == "Linux" else None
    attempts = []

    # Try every GPU codec on every available ffmpeg build. The newest ffmpeg
    # may refuse NVENC on an older driver (API mismatch), while the cached 7.1
    # build works — so the build is part of the probe, not a global constant.
    for gpu in targets:
        for codec_key in _candidate_codecs_for_gpu(gpu, sysname):
            spec = build_video_encode_spec(codec_key, enc, vaapi_device=vaapi_dev)
            if codec_key == "h264_vaapi" and not vaapi_dev:
                attempts.append({"gpu": gpu["name"], "codec": spec["codec"],
                                 "ok": False, "detail": "no /dev/dri/renderD* device"})
                continue
            for build in builds:
                binary = build["ffmpeg"]
                avail = _ffmpeg_available_encoders(binary) if probe else None
                if avail is not None and spec["codec"] not in avail:
                    attempts.append({"gpu": gpu["name"], "codec": spec["codec"],
                                     "ffmpeg": binary, "ffmpeg_source": build["source"],
                                     "ok": False,
                                     "detail": "encoder not built into this ffmpeg"})
                    continue
                if probe:
                    ok, detail, diag = _probe_encoder_spec(spec, binary)
                    att = {"gpu": gpu["name"], "codec": spec["codec"],
                           "ffmpeg": binary, "ffmpeg_source": build["source"],
                           "ok": ok, "detail": detail}
                    att.update(diag)
                    attempts.append(att)
                    if not ok:
                        continue
                spec.update({
                    "mode": mode,
                    "gpu": gpu,
                    "gpus_detected": gpus,
                    "discrete_gpus": discrete_gpus,
                    "ffmpeg": binary,
                    "ffprobe": build["ffprobe"],
                    "ffmpeg_source": build["source"],
                    "reason": "using %s GPU encoder %s (%s) via %s ffmpeg" % (
                        "discrete" if gpu.get("discrete") else "integrated",
                        spec["codec"], gpu["name"], build["source"],
                    ),
                    "probe_attempts": attempts,
                })
                return spec

    cpu_spec["probe_attempts"] = attempts
    diag_hint = ""
    for a in attempts:
        if a.get("nvenc_required") and a.get("nvenc_found"):
            diag_hint = (" (NVENC API %s required, driver reports %s; "
                         "run `python scripts/bootstrap.py --nvenc-ffmpeg` or "
                         "update the NVIDIA driver)" % (a["nvenc_required"], a["nvenc_found"]))
            break
    cpu_spec["reason"] = "hardware encoder probe failed; fallback to CPU libx264" + diag_hint
    return cpu_spec


def cached_model_path(model_name):
    """Resolve an already-downloaded faster-whisper snapshot, or None.

    Loading a local path means WhisperModel never calls
    huggingface_hub.snapshot_download, so a proxied/offline machine works
    without HF_ENDPOINT. bootstrap.py downloads into ~/.cache/huggingface/hub.
    """
    if Path(model_name).is_dir():
        return Path(model_name)
    repo = "models--Systran--faster-whisper-%s" % model_name
    root = Path.home() / ".cache" / "huggingface" / "hub" / repo
    snaps = root / "snapshots"
    if not snaps.is_dir():
        return None
    ref = root / "refs" / "main"
    if ref.is_file():
        p = snaps / ref.read_text(encoding="utf-8").strip()
        if (p / "model.bin").is_file():
            return p
    for p in sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_dir() and (p / "model.bin").is_file():
            return p
    return None


def prepare_cuda_runtime():
    """Register CUDA DLL dirs from pip-installed nvidia-* wheels (Windows).

    ctranslate2 wheels bundle cudnn64_9.dll but not cublas64_12.dll. On
    Windows, Python 3.8+ no longer searches PATH for a .pyd's dependencies,
    so os.add_dll_directory() is required for CUDA transcription to work.
    bootstrap installs nvidia-cublas-cu12 into the managed venv.
    """
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return []
    import sysconfig
    base = Path(sysconfig.get_paths().get("purelib") or "") / "nvidia"
    if not base.is_dir():
        return []
    added = []
    for bindir in sorted(base.glob("*/bin")):
        try:
            os.add_dll_directory(str(bindir))
            added.append(str(bindir))
        except Exception:
            pass
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
    return added


def select_asr_device(hwaccel_mode=None, gpus=None):
    """Decide faster-whisper (device, compute_type, reason) with discrete-GPU priority."""
    mode = (hwaccel_mode or os.environ.get("RCO_HWACCEL") or "discrete").strip().lower()
    if mode not in HWACCEL_MODES:
        mode = "discrete"
    if mode == "cpu":
        return "cpu", "int8", "forced cpu mode"

    gpus = detect_gpus() if gpus is None else list(gpus)
    has_nv = any(g.get("vendor") == "nvidia" and g.get("discrete") for g in gpus)
    if not has_nv:
        return "cpu", "int8", "no NVIDIA discrete GPU detected for CUDA ASR; using CPU int8"

    prepare_cuda_runtime()
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16", "NVIDIA discrete GPU detected with CUDA support"
        return "cpu", "int8", "NVIDIA GPU detected but ctranslate2 CUDA device count is 0; using CPU int8"
    except Exception as exc:
        return "cpu", "int8", "CUDA runtime unavailable (%s); using CPU int8" % exc


def venv_python():
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def has_venv():
    return venv_python().is_file()


def ensure_venv_reexec():
    """Re-run the calling script with the managed venv interpreter, if present.

    This removes the classic portability trap: the user no longer has to
    remember to activate a venv before running scan.py.
    """
    if os.environ.get(REEXEC_FLAG) == "1" or not has_venv():
        return
    target = venv_python().resolve()
    try:
        if Path(sys.executable).resolve() == target:
            return
    except Exception:
        return
    script = Path(sys.argv[0]).resolve()
    env = dict(os.environ)
    env[REEXEC_FLAG] = "1"
    print("[runtime] switching to managed venv: %s" % target, file=sys.stderr)
    result = subprocess.run([str(target), str(script), *sys.argv[1:]], env=env)
    sys.exit(result.returncode)


def probe_venv():
    """Return (ok, detail) for faster-whisper inside the managed venv."""
    if not has_venv():
        return False, "no managed venv yet (run scripts/bootstrap.py)"
    result = subprocess.run(
        [str(venv_python()), "-c",
         "import faster_whisper; print(getattr(faster_whisper, '__version__', 'installed'))"],
        capture_output=True, text=True, errors="replace")
    if result.returncode == 0:
        return True, result.stdout.strip()
    return False, (result.stderr or result.stdout).strip()[-400:]


def ffmpeg_hint():
    system = __import__("platform").system()
    if system == "Windows":
        return "winget install --id Gyan.FFmpeg   (或 choco install ffmpeg)"
    if system == "Darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg   (或 sudo dnf install ffmpeg)"


def session_requirements():
    return [
        "命令执行 + 本机文件读写（跑 ffmpeg / Python 脚本）",
        "视觉能力：逐张判定抽帧图 —— 纯文本模型做不了画面通道",
        "文件交付能力：把 MP4 作为附件／文件卡片交回同一个会话",
    ]
