#!/usr/bin/env python3
"""Hardened media preflight & ffprobe wrapper for the batch pipeline.

Honors RCO_FFMPEG -> cached NVENC build -> PATH via engines._runtime.resolve_ffmpeg_pair().
Normalizes all timestamps to source milliseconds with explicit format and per-stream start_time_ms.
Stdlib only.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

try:
    from ._runtime import (
        detect_gpus,
        ffmpeg_candidates,
        probe_venv,
        resolve_ffmpeg_pair,
        select_video_encoder,
        venv_python,
    )
except ImportError:
    from _runtime import (  # type: ignore
        detect_gpus,
        ffmpeg_candidates,
        probe_venv,
        resolve_ffmpeg_pair,
        select_video_encoder,
        venv_python,
    )


def run(cmd, timeout=15):
    return subprocess.run(
        cmd, capture_output=True, text=True, errors="replace", timeout=timeout
    )


def check_deps():
    ffmpeg_bin, ffprobe_bin, ff_source = resolve_ffmpeg_pair()
    rep = {
        "python": sys.version.split()[0],
        "python_ok": sys.version_info >= (3, 10),
        "ffmpeg_source": ff_source,
    }
    ok = rep["python_ok"]
    for label, binary in (("ffmpeg", ffmpeg_bin), ("ffprobe", ffprobe_bin)):
        try:
            r = run([binary, "-version"], timeout=8)
            if r.returncode == 0:
                rep[label] = binary
                rep[label + "_version"] = r.stdout.splitlines()[0] if r.stdout else "unknown"
            else:
                rep[label] = "MISSING"
                ok = False
        except Exception:
            rep[label] = "MISSING"
            ok = False

    ok_venv, detail = probe_venv()
    if ok_venv:
        rep["faster_whisper"] = "installed in managed venv: %s" % detail
        rep["faster_whisper_venv"] = str(venv_python())
    else:
        try:
            import faster_whisper  # noqa: F401
            rep["faster_whisper"] = getattr(faster_whisper, "__version__", "installed")
        except Exception:
            rep["faster_whisper"] = "NOT_INSTALLED (optional when using FunASR)"

    try:
        import funasr  # noqa: F401
        rep["funasr"] = getattr(funasr, "__version__", "installed")
    except Exception:
        rep["funasr"] = "MISSING"

    rep["ok"] = ok
    if not ok:
        rep["missing_required"] = [k for k in ("ffmpeg", "ffprobe") if rep[k] == "MISSING"]

    if rep.get("ffmpeg") and rep["ffmpeg"] != "MISSING":
        gpus = detect_gpus()
        enc_spec = select_video_encoder(hwaccel_mode=None, gpus=gpus, probe=True)
        attempts = []
        for a in enc_spec.get("probe_attempts", []) or []:
            attempts.append({
                k: a.get(k)
                for k in (
                    "codec", "ffmpeg_source", "ok", "nvenc_loaded",
                    "nvenc_required", "nvenc_found", "min_driver", "detail",
                )
                if a.get(k) is not None
            })
        rep["gpu_acceleration"] = {
            "policy": enc_spec.get("mode"),
            "gpus_detected": gpus,
            "discrete_gpus": [g["name"] for g in gpus if g.get("discrete")],
            "selected_encoder": enc_spec.get("codec"),
            "hardware_render": enc_spec.get("hardware", False),
            "ffmpeg": enc_spec.get("ffmpeg"),
            "ffmpeg_source": enc_spec.get("ffmpeg_source"),
            "ffmpeg_candidates": ffmpeg_candidates(),
            "reason": enc_spec.get("reason"),
            "attempts": attempts,
        }
    return rep


def _fps(value):
    if not value or value in ("0/0", "N/A"):
        return None
    try:
        num, den = value.split("/")
        return float(num) / float(den) if float(den) else None
    except Exception:
        return None


def _rotation(stream):
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                return int(float(sd["rotation"]))
            except Exception:
                pass
    tags = stream.get("tags", {}) or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"]))
        except Exception:
            pass
    if stream.get("displaymatrix"):
        return "displaymatrix-present"
    return 0


def probe_video(video, timeout=15):
    """Probe video streams, duration, start_time_ms, VFR, rotation, audio & subtitle tracks."""
    _, ffprobe_bin, _ = resolve_ffmpeg_pair()
    try:
        r = run(
            [ffprobe_bin, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)],
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "ffprobe timeout (%ss)" % timeout}
    except Exception as exc:
        return {"ok": False, "error": "ffprobe exec failed", "detail": str(exc)}

    if r.returncode != 0:
        return {"ok": False, "error": "ffprobe failed", "detail": r.stderr.strip()[-800:]}
    try:
        raw = json.loads(r.stdout)
    except Exception as exc:
        return {"ok": False, "error": "ffprobe output is not JSON", "detail": str(exc)}

    fmt = raw.get("format", {}) or {}
    try:
        duration_ms = int(round(float(fmt.get("duration", 0)) * 1000))
    except Exception:
        duration_ms = 0
    try:
        start_time_ms = int(round(float(fmt.get("start_time", 0)) * 1000))
    except Exception:
        start_time_ms = 0

    streams, audio, subtitles, videos = [], [], [], []
    for s in raw.get("streams", []) or []:
        idx = s.get("index")
        ctype = s.get("codec_type")
        try:
            s_start_ms = int(round(float(s.get("start_time", 0)) * 1000)) if s.get("start_time") is not None else 0
        except Exception:
            s_start_ms = 0
        try:
            s_dur_ms = int(round(float(s.get("duration", 0)) * 1000)) if s.get("duration") is not None else None
        except Exception:
            s_dur_ms = None

        base = {
            "ffprobe_index": idx,
            "type": ctype,
            "codec": s.get("codec_name"),
            "start_time_ms": s_start_ms,
            "duration_ms": s_dur_ms,
        }
        if ctype == "video":
            rf, af = _fps(s.get("r_frame_rate")), _fps(s.get("avg_frame_rate"))
            base.update({
                "width": s.get("width"),
                "height": s.get("height"),
                "r_frame_rate": s.get("r_frame_rate"),
                "avg_frame_rate": s.get("avg_frame_rate"),
                "fps": round(af or rf or 30.0, 4),
                "vfr_suspect": bool(rf and af and abs(rf - af) > 0.01),
                "rotation": _rotation(s),
                "sample_aspect_ratio": s.get("sample_aspect_ratio"),
                "display_aspect_ratio": s.get("display_aspect_ratio"),
                "is_cover_art": bool((s.get("disposition", {}) or {}).get("attached_pic")),
            })
            if not base["is_cover_art"]:
                videos.append(base)
        elif ctype == "audio":
            n = len(audio)
            base.update({
                "track_id": "a:%d" % n,
                "channels": s.get("channels"),
                "sample_rate": s.get("sample_rate"),
            })
            audio.append(base)
        elif ctype == "subtitle":
            n = len(subtitles)
            base["track_id"] = "s:%d" % n
            subtitles.append(base)
        streams.append(base)

    video_start_time_ms = videos[0]["start_time_ms"] if videos else start_time_ms
    audio_start_times = {a["track_id"]: a["start_time_ms"] for a in audio}

    # Compute effective display orientation (portrait vs landscape)
    display_width = videos[0].get("width") if videos else None
    display_height = videos[0].get("height") if videos else None
    rot = videos[0].get("rotation", 0) if videos else 0
    if isinstance(rot, int) and abs(rot) in (90, 270) and display_width and display_height:
        display_width, display_height = display_height, display_width

    notes = []
    if not videos:
        notes.append("NO_PLAYABLE_VIDEO_STREAM")
    if not audio:
        notes.append("NO_AUDIO_TRACK (confirmed by ffprobe; do NOT infer from ASR failure)")
    if any(v.get("vfr_suspect") for v in videos):
        notes.append("VFR_SUSPECT: cut points must use PTS, never frame numbers")
    if any(v.get("rotation") not in (0, None) for v in videos):
        notes.append("ROTATION_METADATA_PRESENT: preserve display orientation, do not re-apply rotate")
    if start_time_ms != 0 or video_start_time_ms != 0:
        notes.append("NON_ZERO_START_TIME: format=%dms video=%dms" % (start_time_ms, video_start_time_ms))

    return {
        "ok": bool(videos) and duration_ms > 0,
        "input": str(Path(video).resolve()),
        "size_bytes": int(fmt.get("size", 0)) if str(fmt.get("size", "0")).isdigit() else None,
        "format_name": fmt.get("format_name"),
        "source_duration_ms": duration_ms,
        "start_time_ms": start_time_ms,
        "video_start_time_ms": video_start_time_ms,
        "audio_start_times_ms": audio_start_times,
        "display_width": display_width,
        "display_height": display_height,
        "is_portrait": bool(display_height and display_width and display_height > display_width),
        "clock": "source_ms (start_time normalised to 0)",
        "video_tracks": videos,
        "audio_tracks": [a["track_id"] for a in audio],
        "subtitle_tracks": [s["track_id"] for s in subtitles],
        "streams": streams,
        "notes": notes,
    }


def main():
    ap = argparse.ArgumentParser(description="hardened preflight: dependency check + ffprobe")
    ap.add_argument("--check-deps", action="store_true", help="only check dependencies")
    ap.add_argument("--video", help="single input file")
    ap.add_argument("--out", help="write probe.json here")
    args = ap.parse_args()

    deps = check_deps()
    result = {"dependencies": deps}
    if args.video:
        if deps.get("ffprobe") == "MISSING":
            result["probe"] = {"ok": False, "error": "ffprobe missing"}
        else:
            p = Path(args.video)
            if not p.is_file():
                result["probe"] = {"ok": False, "error": "input not found", "input": str(p)}
            else:
                result["probe"] = probe_video(str(p))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not deps["ok"]:
        return 2
    if args.video and not result.get("probe", {}).get("ok"):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
