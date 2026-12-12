#!/usr/bin/env python3
"""Hardened cut / verify / time_map / selftest engine for the 2000/day pipeline.

Upgrades over remove-commerce-overlays/scripts/cut.py:
  - Absorbs v1.5.0 fixes: `-avoid_negative_ts auto` (prevents AAC priming delay drift),
    optional `--fit-1080p` / `--output-width`, output overwrite guard, dimension verification.
  - Hybrid `-ss` seeking with `start_time_ms` alignment from probe.json.
  - 8ms audio micro-fade on internal splice edges to avoid click/pop artifacts.
  - Cross-process `NvencSlotLock` to prevent NVENC session collisions.
  - Bidirectional `time_map.json` generation & `map_cleaned_interval_to_source()`.
  - Hardened `verify()` including exact stream count checks and splice-point A/V sync offset (<=40ms).
  - Strict `finding_schema` validation, subtitle `dropped_streams` guard, and
    `user_confirmed` / `--confirm-high-removal` unlock for human-approved plans.
  - Automatic cleanup of temporary segment files on verified pass.

Stdlib only.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

sys.dont_write_bytecode = True

try:
    from ._runtime import (
        HWACCEL_MODES,
        NvencSlotLock,
        _classify_gpu,
        build_video_encode_spec,
        select_video_encoder,
    )
    from .probe import probe_video
except ImportError:
    from _runtime import (  # type: ignore
        HWACCEL_MODES,
        NvencSlotLock,
        _classify_gpu,
        build_video_encode_spec,
        select_video_encoder,
    )
    from probe import probe_video  # type: ignore

SPEC = (
    Path(__file__).resolve().parent.parent
    / "remove-commerce-overlays"
    / "references"
    / "workflow.json"
)
REQUIRED_KEYS = [
    "source_duration_ms", "scan_coverage", "findings", "delete_intervals",
    "keep_intervals", "review_intervals", "dropped_streams", "qa_status", "mode",
]
FINDING_REQUIRED_KEYS = [
    "id", "start_ms", "end_ms", "channel", "track_id", "category", "evidence", "decision",
]
VALID_CHANNELS = {"visual", "audio"}
VALID_CATEGORIES = {"shopping_cart", "product_price", "shipping_insurance"}
VALID_DECISIONS = {"cut", "review", "keep"}
INCOMPLETE = ("incomplete", "pending_session_review")


def load_settings(spec_path=None):
    target = Path(spec_path) if spec_path else SPEC
    try:
        return json.loads(target.read_text(encoding="utf-8"))["settings"]
    except Exception:
        return {
            "merge_gap_ms": 200,
            "review_if_removed_fraction_at_least": 0.5,
            "review_policy": "hold",
            "duration_tolerance_ms": 250,
            "sync_tolerance_ms": 40,
            "encoding": {},
        }


def run(cmd, timeout=None):
    return subprocess.run(
        cmd, capture_output=True, text=True, errors="replace", timeout=timeout
    )


# ---------- interval & time_map logic ----------

def merge(intervals, gap_ms):
    """Merge overlapping or nearby half-open [start,end) intervals."""
    xs = sorted((int(a), int(b)) for a, b in intervals)
    out = []
    for s, e in xs:
        if e <= s:
            continue
        if out and s <= out[-1][1] + gap_ms:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def complement(deletes, duration_ms):
    """Keep intervals = full length minus deleted half-open intervals."""
    keeps, cur = [], 0
    for s, e in deletes:
        s, e = max(0, min(s, duration_ms)), max(0, min(e, duration_ms))
        if s > cur:
            keeps.append((cur, s))
        cur = max(cur, e)
    if cur < duration_ms:
        keeps.append((cur, duration_ms))
    return keeps


def as_pairs(items):
    return [(int(x["start_ms"]), int(x["end_ms"])) for x in items]


def build_time_map(keep_intervals, source_duration_ms):
    """Build exact bidirectional mapping between source_ms and cleaned_ms."""
    pairs = sorted((int(a), int(b)) for a, b in keep_intervals)
    segments = []
    splice_points = []
    cleaned_cursor = 0
    for idx, (s, e) in enumerate(pairs):
        dur = e - s
        if idx > 0:
            splice_points.append(cleaned_cursor)
        segments.append({
            "index": idx,
            "source_start_ms": s,
            "source_end_ms": e,
            "cleaned_start_ms": cleaned_cursor,
            "cleaned_end_ms": cleaned_cursor + dur,
            "duration_ms": dur,
        })
        cleaned_cursor += dur
    return {
        "source_duration_ms": int(source_duration_ms),
        "cleaned_duration_ms": cleaned_cursor,
        "segment_count": len(segments),
        "splice_points_ms": splice_points,
        "segments": segments,
    }


def map_cleaned_interval_to_source(time_map, cleaned_start_ms, cleaned_end_ms):
    """Map a half-open interval [cleaned_start_ms, cleaned_end_ms) back to source_ms.

    Automatically splits intervals that span across one or more splice points.
    """
    a = int(cleaned_start_ms)
    b = int(cleaned_end_ms)
    if b <= a:
        return []
    mapped = []
    for seg in time_map.get("segments", []):
        cs, ce = int(seg["cleaned_start_ms"]), int(seg["cleaned_end_ms"])
        u = max(a, cs)
        v = min(b, ce)
        if u < v:
            ss = int(seg["source_start_ms"])
            mapped.append((ss + (u - cs), ss + (v - cs)))
    return mapped


def coverage_incomplete(scan_coverage):
    if not isinstance(scan_coverage, dict):
        return True
    if str(scan_coverage.get("visual", "")).lower() in INCOMPLETE:
        return True
    for v in (scan_coverage.get("audio_tracks", {}) or {}).values():
        if str(v).lower() in INCOMPLETE:
            return True
    return bool(scan_coverage.get("incomplete_intervals"))


def validate_findings_schema(findings, duration_ms):
    errors = []
    if not isinstance(findings, list):
        return ["findings must be a list"]
    for i, f in enumerate(findings):
        if not isinstance(f, dict):
            errors.append("findings[%d] must be an object" % i)
            continue
        missing = [k for k in FINDING_REQUIRED_KEYS if k not in f]
        if missing:
            errors.append("findings[%d] missing keys: %s" % (i, ", ".join(missing)))
            continue
        if f["channel"] not in VALID_CHANNELS:
            errors.append("findings[%d] invalid channel: %r" % (i, f["channel"]))
        if f["category"] not in VALID_CATEGORIES:
            errors.append("findings[%d] invalid category: %r" % (i, f["category"]))
        if f["decision"] not in VALID_DECISIONS:
            errors.append("findings[%d] invalid decision: %r" % (i, f["decision"]))
        if not str(f["track_id"]).strip():
            errors.append("findings[%d] empty track_id" % i)
        try:
            s, e = int(f["start_ms"]), int(f["end_ms"])
            if s < 0 or e > duration_ms or s >= e:
                errors.append("findings[%d] invalid span [%d,%d)" % (i, s, e))
        except Exception:
            errors.append("findings[%d] non-integer start_ms/end_ms" % i)
    return errors


def _dropped_track_ids(plan):
    ids = set()
    for item in plan.get("dropped_streams", []) or []:
        s = item if isinstance(item, str) else str((item or {}).get("track_id", ""))
        if s.strip():
            ids.add(s.strip())
    return ids


def evaluate_plan(plan, settings, probe_info=None, confirm_high_removal=False):
    """Validate structure + interval math + schema + subtitle policy, and decide render gate."""
    errors, warnings = [], []
    for k in REQUIRED_KEYS:
        if k not in plan:
            errors.append("missing required key: %s" % k)
    if errors:
        return {"valid": False, "can_render": False, "errors": errors, "warnings": warnings}

    dur = int(plan["source_duration_ms"])
    if dur <= 0:
        errors.append("source_duration_ms must be positive")
    deletes = as_pairs(plan["delete_intervals"])
    keeps = as_pairs(plan["keep_intervals"])
    reviews = as_pairs(plan["review_intervals"])

    for label, pairs in (
        ("delete_intervals", deletes),
        ("keep_intervals", keeps),
        ("review_intervals", reviews),
    ):
        for s, e in pairs:
            if s < 0 or e > dur or s >= e:
                errors.append("%s has invalid/out-of-range interval [%d,%d)" % (label, s, e))
    for label, pairs in (("delete_intervals", deletes), ("keep_intervals", keeps)):
        ordered = sorted(pairs)
        for i in range(1, len(ordered)):
            if ordered[i][0] < ordered[i - 1][1]:
                errors.append("%s has overlapping intervals (must be merged)" % label)

    gap = int(settings.get("merge_gap_ms", 200))
    merged = merge(deletes, gap)
    expected_keeps = complement(merged, dur)
    if sorted(keeps) != sorted(expected_keeps):
        errors.append("keep_intervals is not the exact complement of merged delete_intervals")
    total = sum(e - s for s, e in merged)
    if any(k[1] > dur for k in keeps):
        errors.append("keep_intervals exceeds source duration")

    removed_fraction = (total / dur) if dur else 0.0
    expected_keep_ms = sum(e - s for s, e in keeps)
    if expected_keep_ms + total != dur:
        errors.append("unexplained coverage gap: kept + deleted != source duration")

    errors.extend(validate_findings_schema(plan.get("findings"), dur))

    # Enforce explicit subtitle accounting (never silently drop soft subtitles)
    if probe_info:
        sub_tracks = probe_info.get("subtitle_tracks") or []
        dropped = _dropped_track_ids(plan)
        unaccounted_subs = [st for st in sub_tracks if st not in dropped]
        if unaccounted_subs:
            errors.append(
                "soft subtitle tracks must be explicitly listed in dropped_streams: %s"
                % ", ".join(unaccounted_subs)
            )

    threshold = float(settings.get("review_if_removed_fraction_at_least", 0.5))
    policy = settings.get("review_policy", "hold")
    qa = plan.get("qa_status")
    mode = plan.get("mode", "auto")
    incomplete = coverage_incomplete(plan["scan_coverage"])
    user_confirmed = bool(confirm_high_removal or plan.get("user_confirmed"))

    if incomplete and qa == "passed":
        errors.append("qa_status=passed is forbidden when scan_coverage is incomplete")
    if reviews and policy == "hold" and qa != "needs_review" and not user_confirmed:
        errors.append("review_intervals present with review_policy=hold requires qa_status=needs_review")
    if not keeps and qa != "no_content":
        errors.append("no keep_intervals requires qa_status=no_content")
    if removed_fraction >= threshold:
        if user_confirmed:
            warnings.append(
                "removed fraction %.3f >= %.3f: unlocked by user_confirmed=true"
                % (removed_fraction, threshold)
            )
        else:
            warnings.append(
                "removed fraction %.3f >= %.3f: needs human confirmation"
                % (removed_fraction, threshold)
            )

    can_render = (
        not errors
        and mode == "auto"
        and qa == "passed"
        and bool(keeps)
        and not incomplete
        and (not (reviews and policy == "hold") or user_confirmed)
        and (removed_fraction < threshold or user_confirmed)
    )
    if mode == "preview":
        can_render = False
        warnings.append("mode=preview: render skipped, deliver cut-plan.json only")
    if qa in ("blocked", "no_content", "needs_review"):
        can_render = False

    return {
        "valid": not errors,
        "can_render": can_render,
        "errors": errors,
        "warnings": warnings,
        "removed_fraction": round(removed_fraction, 4),
        "expected_keep_ms": expected_keep_ms,
        "merged_deletes": [list(x) for x in merged],
        "user_confirmed": user_confirmed,
    }


# ---------- render + verify ----------

def scale_filter(enc):
    """Optional output DOWNSCALE only. Never upscales smaller sources."""
    if enc.get("fit_1080p"):
        return (
            "scale=w='min(iw,if(gte(iw,ih),1920,1080))':"
            "h='min(ih,if(gte(iw,ih),1080,1920))':"
            "force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
        )
    w = int(enc.get("output_width") or 0)
    if w <= 0:
        return None
    return "scale='min(%d,iw)':-2:flags=lanczos" % w


def video_encode_args(enc, spec):
    """Insert optional downscale before hardware upload (including VAAPI)."""
    args = list(spec["video_args"])
    scale = scale_filter(enc)
    if not scale:
        return args
    if "-vf" in args:
        i = args.index("-vf") + 1
        args[i] = scale + "," + args[i]
    else:
        args[:0] = ["-vf", scale]
    return args


def _audio_fade_filter(s_ms, e_ms, source_duration_ms, fade_ms):
    """Build subtle audio micro-fade on internal splice edges to avoid click/pop."""
    if fade_ms <= 0:
        return None
    dur_ms = e_ms - s_ms
    if dur_ms <= fade_ms * 4:
        return None
    parts = []
    fade_s = fade_ms / 1000.0
    if s_ms > 0:
        parts.append("afade=t=in:st=0:d=%.4f" % fade_s)
    if source_duration_ms > 0 and e_ms < source_duration_ms:
        out_st = max(0.0, (dur_ms - fade_ms) / 1000.0)
        parts.append("afade=t=out:st=%.4f:d=%.4f" % (out_st, fade_s))
    return ",".join(parts) if parts else None


def _render_segments(
    video,
    keeps,
    seg_dir,
    maps,
    enc,
    enc_spec,
    source_start_ms=0,
    source_duration_ms=0,
    has_audio=True,
    audio_edge_fade_ms=8,
    timeout_sec=90,
):
    seg_dir.mkdir(parents=True, exist_ok=True)
    segs = []
    ffmpeg_bin = enc_spec.get("ffmpeg") or "ffmpeg"
    for i, (s, e) in enumerate(keeps):
        seg = seg_dir / ("seg_%05d.mp4" % i)
        actual_start_s = max(0.0, (s + source_start_ms) / 1000.0)
        dur_s = (e - s) / 1000.0

        # Hybrid seek: fast input seek to ~5s before target, then frame-accurate output seek
        if actual_start_s > 5.0:
            pre_seek = ["-ss", "%.6f" % (actual_start_s - 5.0)]
            post_seek = ["-ss", "5.000000"]
        else:
            pre_seek = []
            post_seek = ["-ss", "%.6f" % actual_start_s]

        af_args = []
        if has_audio:
            af = _audio_fade_filter(s, e, source_duration_ms, audio_edge_fade_ms)
            if af:
                af_args = ["-af", af]

        cmd = [
            ffmpeg_bin, "-hide_banner", "-nostdin", "-y",
            *enc_spec["input_args"],
            *pre_seek,
            "-i", str(video),
            *post_seek,
            "-t", "%.6f" % dur_s,
            *maps,
            *video_encode_args(enc, enc_spec),
            *af_args,
            "-c:a", enc.get("audio_codec", "aac"),
            "-b:a", enc.get("audio_bitrate", "192k"),
            "-fps_mode", enc.get("fps_mode", "vfr"),
            # Preserve MP4 edit lists; forcing make_zero accumulates AAC priming delay on concat.
            "-avoid_negative_ts", "auto",
            "-map_metadata", "0",
            str(seg),
        ]
        try:
            r = run(cmd, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return None, {"stage": "segment", "index": i, "error": "segment render timeout (%ss)" % timeout_sec}
        if r.returncode != 0 or not seg.is_file():
            return None, {"stage": "segment", "index": i, "error": r.stderr.strip()[-800:]}
        segs.append(seg)
    return segs, None


def render(
    video,
    plan,
    output,
    settings,
    hwaccel=None,
    *,
    probe_info=None,
    fit_1080p=False,
    output_width=0,
    nvenc_max_slots=8,
    audio_edge_fade_ms=8,
    work_dir=None,
    timeouts=None,
):
    output = Path(output)
    outdir = output.parent
    outdir.mkdir(parents=True, exist_ok=True)
    seg_dir = (Path(work_dir) if work_dir else (outdir / "_work")) / "segments"
    timeouts = timeouts or {}

    if probe_info is None:
        probe_info = probe_video(str(video), timeout=int(timeouts.get("probe", 15)))

    keeps = sorted(as_pairs(plan["keep_intervals"]))
    source_duration_ms = int(plan["source_duration_ms"])
    source_start_ms = int((probe_info or {}).get("start_time_ms") or 0)

    enc = dict(settings.get("encoding", {}) or {})
    enc.update(fit_1080p=fit_1080p, output_width=output_width)

    dropped_audio = set()
    for item in plan.get("dropped_streams", []) or []:
        s = item if isinstance(item, str) else str((item or {}).get("track_id", ""))
        m = re.match(r"a:(\d+)$", s.strip())
        if m:
            dropped_audio.add(int(m.group(1)))

    enc_spec = select_video_encoder(hwaccel_mode=hwaccel, enc_settings=enc)
    ffprobe_bin = enc_spec.get("ffprobe") or "ffprobe"

    total_audio_tracks = len((probe_info or {}).get("audio_tracks") or [])
    if dropped_audio:
        kept_audio_indices = [i for i in range(total_audio_tracks) if i not in dropped_audio]
        maps = ["-map", "0:v:0"] + [a for i in kept_audio_indices for a in ("-map", "0:a:%d" % i)]
        expected_audio_count = len(kept_audio_indices)
    else:
        maps = ["-map", "0:v:0", "-map", "0:a?"]
        expected_audio_count = total_audio_tracks

    has_audio = expected_audio_count > 0
    fallback_to_cpu = False
    fallback_reason = None
    seg_timeout = int(timeouts.get("segment", 90))

    # A lock failure must never start an unguarded NVENC session. Reuse the CPU retry path.
    err = None
    with ExitStack() as stack:
        if enc_spec.get("hardware") and enc_spec.get("codec") == "h264_nvenc":
            try:
                stack.enter_context(NvencSlotLock(max_slots=nvenc_max_slots))
            except OSError as exc:
                fallback_reason = "NVENC slot unavailable: %s" % exc
        if not fallback_reason:
            segs, err = _render_segments(
                video, keeps, seg_dir, maps, enc, enc_spec,
                source_start_ms=source_start_ms,
                source_duration_ms=source_duration_ms,
                has_audio=has_audio,
                audio_edge_fade_ms=audio_edge_fade_ms,
                timeout_sec=seg_timeout,
            )

    if (err or fallback_reason) and enc_spec.get("hardware"):
        fallback_to_cpu = True
        fallback_reason = fallback_reason or "segment %d failed with %s: %s" % (
            err["index"], enc_spec["codec"], err["error"][-240:]
        )
        cpu_spec = build_video_encode_spec("libx264", enc)
        cpu_spec.update({
            "mode": enc_spec.get("mode"),
            "gpu": None,
            "reason": "runtime fallback to CPU libx264 after hardware render failure",
            "ffmpeg": enc_spec.get("ffmpeg") or "ffmpeg",
            "ffprobe": ffprobe_bin,
            "ffmpeg_source": enc_spec.get("ffmpeg_source"),
        })
        enc_spec = cpu_spec
        segs, err = _render_segments(
            video, keeps, seg_dir, maps, enc, enc_spec,
            source_start_ms=source_start_ms,
            source_duration_ms=source_duration_ms,
            has_audio=has_audio,
            audio_edge_fade_ms=audio_edge_fade_ms,
            timeout_sec=seg_timeout,
        )

    if err:
        return {
            "ok": False,
            "stage": err["stage"],
            "index": err["index"],
            "encoder": enc_spec["codec"],
            "hardware": enc_spec.get("hardware", False),
            "fallback_to_cpu": fallback_to_cpu,
            "error": err["error"],
        }

    listfile = seg_dir / "concat.txt"
    lines = []
    for seg in segs:
        p = seg.resolve().as_posix().replace("'", "'\\''")
        lines.append("file '%s'" % p)
    listfile.write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        r = run(
            [
                enc_spec.get("ffmpeg") or "ffmpeg", "-hide_banner", "-nostdin", "-y",
                "-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy",
                "-movflags", enc.get("movflags", "+faststart"), str(output),
            ],
            timeout=int(timeouts.get("concat", 60)),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "concat", "encoder": enc_spec["codec"], "error": "concat timeout"}

    if r.returncode != 0 or not output.is_file():
        return {
            "ok": False,
            "stage": "concat",
            "encoder": enc_spec["codec"],
            "error": r.stderr.strip()[-800:],
        }

    time_map = build_time_map(keeps, source_duration_ms)
    time_map_path = outdir / "time_map.json"
    time_map_path.write_text(json.dumps(time_map, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "segments": len(segs),
        "segment_dir": str(seg_dir),
        "output": str(output),
        "time_map_path": str(time_map_path),
        "time_map": time_map,
        "expected_audio_count": expected_audio_count,
        "hwaccel_mode": enc_spec.get("mode"),
        "encoder": enc_spec["codec"],
        "hardware": enc_spec.get("hardware", False),
        "gpu": (enc_spec.get("gpu") or {}).get("name"),
        "ffmpeg": enc_spec.get("ffmpeg"),
        "ffmpeg_source": enc_spec.get("ffmpeg_source"),
        "ffprobe": ffprobe_bin,
        "encoder_reason": enc_spec.get("reason"),
        "fallback_to_cpu": fallback_to_cpu,
        "fallback_reason": fallback_reason,
    }


def check_splice_av_sync(output, splice_points_ms, ffprobe_bin="ffprobe", tol_ms=40, timeout_sec=30):
    """Verify A/V packet PTS alignment within +-2s of each splice point."""
    if not splice_points_ms:
        return {"ok": True, "checked_splices": 0, "max_offset_ms": 0.0, "tolerance_ms": tol_ms, "details": []}

    details = []
    max_offset = 0.0
    for sp_ms in splice_points_ms:
        lo = max(0.0, (sp_ms - 2000) / 1000.0)
        hi = (sp_ms + 2000) / 1000.0
        target = sp_ms / 1000.0
        try:
            r = run(
                [
                    ffprobe_bin, "-v", "error",
                    "-read_intervals", "%.3f%%%.3f" % (lo, hi),
                    "-show_packets", "-show_entries", "packet=codec_type,pts_time",
                    "-of", "json", str(output),
                ],
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "av_sync", "error": "ffprobe packet sync check timeout"}
        if r.returncode != 0:
            return {"ok": False, "stage": "av_sync", "error": r.stderr.strip()[-400:]}
        try:
            pkts = json.loads(r.stdout).get("packets") or []
        except Exception as exc:
            return {"ok": False, "stage": "av_sync", "error": "invalid packet json: %s" % exc}

        v_pts = sorted(float(p["pts_time"]) for p in pkts if p.get("codec_type") == "video" and p.get("pts_time") not in (None, "N/A"))
        a_pts = sorted(float(p["pts_time"]) for p in pkts if p.get("codec_type") == "audio" and p.get("pts_time") not in (None, "N/A"))
        if not v_pts or not a_pts:
            details.append({"splice_ms": sp_ms, "offset_ms": None, "note": "missing video or audio packets in window"})
            continue

        # Compare nearest video packet to splice point against nearest audio packet to that video packet
        nearest_v = min(v_pts, key=lambda t: abs(t - target))
        nearest_a = min(a_pts, key=lambda t: abs(t - nearest_v))
        offset_ms = round(abs(nearest_v - nearest_a) * 1000.0, 2)
        max_offset = max(max_offset, offset_ms)
        details.append({"splice_ms": sp_ms, "nearest_v_ms": round(nearest_v * 1000, 1), "nearest_a_ms": round(nearest_a * 1000, 1), "offset_ms": offset_ms})

    return {
        "ok": max_offset <= tol_ms,
        "checked_splices": len(splice_points_ms),
        "max_offset_ms": round(max_offset, 2),
        "tolerance_ms": tol_ms,
        "details": details,
    }


def verify(
    output,
    expected_keep_ms,
    settings,
    ffprobe_bin="ffprobe",
    ffmpeg_bin="ffmpeg",
    *,
    expected_audio_count=None,
    splice_points_ms=None,
    fit_1080p=False,
    output_width=0,
    timeouts=None,
):
    timeouts = timeouts or {}
    tol = int(settings.get("duration_tolerance_ms", 250))
    sync_tol = int(settings.get("sync_tolerance_ms", 40))

    r = run(
        [
            ffprobe_bin, "-v", "error",
            "-show_entries", "format=duration:stream=codec_type,width,height",
            "-of", "json", str(output),
        ],
        timeout=int(timeouts.get("probe", 15)),
    )
    try:
        info = json.loads(r.stdout)
        actual_ms = round(float(info["format"]["duration"]) * 1000)
        streams = info["streams"]
    except Exception:
        return {"ok": False, "stage": "ffprobe", "error": r.stderr.strip()[-400:]}

    delta = abs(actual_ms - expected_keep_ms)
    if delta > tol:
        return {
            "ok": False, "stage": "duration", "actual_ms": actual_ms,
            "expected_ms": expected_keep_ms, "delta_ms": delta, "tolerance_ms": tol,
        }

    types = [s["codec_type"] for s in streams]
    if "video" not in types:
        return {"ok": False, "stage": "streams", "error": "no video stream", "types": types}

    actual_audio_count = types.count("audio")
    if expected_audio_count is not None and actual_audio_count != expected_audio_count:
        return {
            "ok": False,
            "stage": "streams",
            "error": "audio stream count mismatch: expected %d, got %d"
            % (expected_audio_count, actual_audio_count),
            "types": types,
        }

    video_stream = streams[types.index("video")]
    dims = [video_stream.get("width"), video_stream.get("height")]
    if dims[0] and dims[1]:
        short_side, long_side = sorted(dims)
        if (fit_1080p and (short_side > 1080 or long_side > 1920)) or (
            output_width and dims[0] > output_width
        ):
            return {"ok": False, "stage": "dimensions", "dimensions": dims}

    try:
        r = run(
            [
                ffmpeg_bin, "-hide_banner", "-nostdin", "-v", "error",
                "-i", str(output), "-map", "0:v", "-map", "0:a?", "-f", "null", "-",
            ],
            timeout=int(timeouts.get("decode", 90)),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "decode", "error": "full decode timeout"}
    if r.returncode != 0 or r.stderr.strip():
        return {"ok": False, "stage": "decode", "error": r.stderr.strip()[-600:]}

    av_sync = {"ok": True, "checked_splices": 0, "max_offset_ms": 0.0, "tolerance_ms": sync_tol}
    if actual_audio_count > 0 and splice_points_ms:
        av_sync = check_splice_av_sync(
            output, splice_points_ms, ffprobe_bin=ffprobe_bin, tol_ms=sync_tol
        )
        if not av_sync["ok"]:
            return {"ok": False, "stage": "av_sync", "av_sync": av_sync}

    return {
        "ok": True,
        "actual_ms": actual_ms,
        "expected_ms": expected_keep_ms,
        "delta_ms": delta,
        "tolerance_ms": tol,
        "stream_types": types,
        "dimensions": dims,
        "full_decode": "clean",
        "av_sync": av_sync,
    }


def cleanup_segments(seg_dir):
    """Remove temporary segment directory after verified render."""
    p = Path(seg_dir)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)


# ---------- selftest ----------

def selftest(settings):
    gap = int(settings.get("merge_gap_ms", 200))
    threshold = float(settings.get("review_if_removed_fraction_at_least", 0.5))
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    check("overlap_merge", merge([(1000, 2000), (1800, 3000)], gap) == [(1000, 3000)])
    check("adjacent_within_gap", merge([(1000, 2000), (2100, 2500)], gap) == [(1000, 2500)])
    check("beyond_gap_not_merged", merge([(1000, 2000), (2300, 2500)], gap) == [(1000, 2000), (2300, 2500)])
    check("complement_gapless", complement([(1000, 2000), (5000, 6000)], 10000) == [(0, 1000), (2000, 5000), (6000, 10000)])
    check("complement_clamps", complement([(-500, 1500), (9000, 12000)], 10000) == [(1500, 9000)])
    check("no_content", complement([(0, 10000)], 10000) == [])

    # Bidirectional time_map tests
    tm = build_time_map([(0, 1000), (2000, 5000), (6000, 10000)], 10000)
    check("time_map_splices", tm["splice_points_ms"] == [1000, 4000], str(tm["splice_points_ms"]))
    check("time_map_single_seg", map_cleaned_interval_to_source(tm, 1500, 2500) == [(2500, 3500)])
    check(
        "time_map_cross_splice",
        map_cleaned_interval_to_source(tm, 800, 4500) == [(800, 1000), (2000, 5000), (6000, 6500)],
        str(map_cleaned_interval_to_source(tm, 800, 4500)),
    )

    def plan_of(deletes, keeps, reviews=None, qa="passed", coverage=None, mode="auto",
                findings=None, dropped=None, user_confirmed=False):
        p = {
            "source_duration_ms": 10000,
            "scan_coverage": coverage or {"visual": "complete", "audio_tracks": {"a:0": "complete"}},
            "findings": findings if findings is not None else [],
            "delete_intervals": [{"start_ms": a, "end_ms": b} for a, b in deletes],
            "keep_intervals": [{"start_ms": a, "end_ms": b} for a, b in keeps],
            "review_intervals": [{"start_ms": a, "end_ms": b} for a, b in (reviews or [])],
            "dropped_streams": dropped or [],
            "qa_status": qa,
            "mode": mode,
        }
        if user_confirmed:
            p["user_confirmed"] = True
        return p

    good = plan_of([(1000, 2000), (5000, 6000)], [(0, 1000), (2000, 5000), (6000, 10000)])
    ev = evaluate_plan(good, settings)
    check("valid_plan_passes", ev["valid"] and ev["can_render"], str(ev["errors"]))
    check("bad_direction_caught", not evaluate_plan(plan_of([(2000, 1000)], [(0, 1000), (2000, 10000)]), settings)["valid"])
    check("negative_caught", not evaluate_plan(plan_of([(-10, 500)], [(0, 500), (500, 10000)]), settings)["valid"])
    check("out_of_range_caught", not evaluate_plan(plan_of([(9000, 11000)], [(0, 9000)]), settings)["valid"])
    check("overlap_caught", not evaluate_plan(plan_of([(1000, 3000), (2000, 4000)], [(0, 1000), (4000, 10000)]), settings)["valid"])
    check("unexplained_gap_caught", not evaluate_plan(plan_of([(1000, 2000)], [(0, 1000), (3000, 10000)]), settings)["valid"])
    check("incomplete_coverage_caught", not evaluate_plan(plan_of([(1000, 2000)], [(0, 1000), (2000, 10000)], coverage={"visual": "incomplete"}), settings)["valid"])
    check("no_content_caught", not evaluate_plan(plan_of([(0, 10000)], [], qa="passed"), settings)["can_render"])

    heavy = plan_of([(0, 6000)], [(6000, 10000)])
    ev_h = evaluate_plan(heavy, settings)
    check("high_removal_guard", not ev_h["can_render"] and ev_h["removed_fraction"] >= threshold)
    ev_h_ok = evaluate_plan(heavy, settings, confirm_high_removal=True)
    check("high_removal_user_confirmed_unlocks", ev_h_ok["valid"] and ev_h_ok["can_render"], str(ev_h_ok["errors"]))

    # Finding schema & subtitle dropped_streams checks
    bad_finding = plan_of([(1000, 2000)], [(0, 1000), (2000, 10000)], findings=[{"id": "f1"}])
    check("finding_schema_caught", not evaluate_plan(bad_finding, settings)["valid"])
    sub_probe = {"subtitle_tracks": ["s:0"]}
    check("unaccounted_subtitle_caught", not evaluate_plan(good, settings, probe_info=sub_probe)["valid"])
    good_sub = plan_of([(1000, 2000), (5000, 6000)], [(0, 1000), (2000, 5000), (6000, 10000)], dropped=["s:0"])
    check("dropped_subtitle_allowed", evaluate_plan(good_sub, settings, probe_info=sub_probe)["can_render"])

    check("review_hold_caught", not evaluate_plan(plan_of([(1000, 2000)], [(0, 1000), (2000, 10000)], reviews=[(3000, 3500)], qa="passed"), settings)["can_render"])
    check("preview_never_renders", not evaluate_plan(plan_of([(1000, 2000)], [(0, 1000), (2000, 10000)], qa="preview", mode="preview"), settings)["can_render"])

    # GPU classification & fit-1080p assertions
    check("classify_nvidia_discrete", _classify_gpu("NVIDIA GeForce RTX 4090", "nvidia", 24576))
    check("classify_amd_rx_discrete", _classify_gpu("AMD Radeon RX 7900 XTX", "amd", 24576))
    check("classify_amd_igpu_not_discrete", not _classify_gpu("AMD Radeon(TM) 780M Graphics", "amd", 512))
    check("classify_intel_arc_b580_discrete", _classify_gpu("Intel(R) Arc(TM) B580 Graphics", "intel", 12288))
    check("classify_intel_arc_b390_igpu", not _classify_gpu("Intel(R) Arc(TM) B390 GPU", "intel", None))
    nv_gpu = [{"name": "NVIDIA RTX 4090", "vendor": "nvidia", "discrete": True}]
    igpu_only = [{"name": "Intel(R) Arc(TM) B390 GPU", "vendor": "intel", "discrete": False}]
    enc_nv = select_video_encoder("discrete", settings.get("encoding"), gpus=nv_gpu, probe=False)
    check("discrete_mode_prefers_nvenc", enc_nv["codec"] == "h264_nvenc" and enc_nv["hardware"] is True)
    enc_igpu_disc = select_video_encoder("discrete", settings.get("encoding"), gpus=igpu_only, probe=False)
    check("discrete_mode_skips_igpu", enc_igpu_disc["codec"] == "libx264" and enc_igpu_disc["hardware"] is False)
    enc_cpu = select_video_encoder("cpu", settings.get("encoding"), gpus=nv_gpu, probe=False)
    check("cpu_mode_forces_libx264", enc_cpu["codec"] == "libx264" and enc_cpu["hardware"] is False)

    nv_spec = build_video_encode_spec("h264_nvenc", settings.get("encoding"))
    nv_args = video_encode_args({"fit_1080p": True}, nv_spec)
    check("fit_preserves_nvenc_quality", "-cq" in nv_args)
    check("fit_disabled_by_default", video_encode_args({}, nv_spec) == nv_spec["video_args"])
    va_args = video_encode_args({"fit_1080p": True}, build_video_encode_spec("h264_vaapi"))
    check("fit_before_vaapi_upload", va_args.count("-vf") == 1 and va_args[va_args.index("-vf") + 1].endswith(",format=nv12,hwupload"))

    failed = [n for n, ok, _ in results if not ok]
    for name, ok, detail in results:
        print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  <- " + detail) if (not ok and detail) else ""))
    print("\n%d/%d passed" % (len(results) - len(failed), len(results)))
    return 0 if not failed else 1


def main():
    ap = argparse.ArgumentParser(description="hardened validate / render / verify cut-plan.json")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plan")
    ap.add_argument("--video")
    ap.add_argument("--output")
    ap.add_argument("--probe", help="optional probe.json for stream/start_time info")
    ap.add_argument("--hwaccel", choices=HWACCEL_MODES, default=None)
    ap.add_argument("--confirm-high-removal", action="store_true",
                    help="allow rendering when removed_fraction >= threshold after human confirmation")
    ap.add_argument("--keep-segments", action="store_true", help="keep temporary segment mp4 files")
    resize = ap.add_mutually_exclusive_group()
    resize.add_argument("--fit-1080p", action="store_true")
    resize.add_argument("--output-width", type=int, default=0)
    args = ap.parse_args()

    if args.output_width < 0 or args.output_width % 2:
        ap.error("--output-width must be a nonnegative even number")
    settings = load_settings()

    if args.selftest:
        return selftest(settings)
    if not (args.plan and args.video and args.output):
        print("need --plan --video --output (or --selftest)")
        return 2

    output = Path(args.output)
    if output.exists() or output.resolve() == Path(args.video).resolve():
        ap.error("choose a new output path to avoid overwriting existing media")

    try:
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": "cannot read plan: %s" % exc}))
        return 3

    probe_info = None
    if args.probe and Path(args.probe).is_file():
        raw_p = json.loads(Path(args.probe).read_text(encoding="utf-8"))
        probe_info = raw_p.get("probe", raw_p)
    else:
        probe_info = probe_video(args.video)

    ev = evaluate_plan(plan, settings, probe_info=probe_info, confirm_high_removal=args.confirm_high_removal)
    report = {"validation": ev}
    if not ev["valid"] or not ev["can_render"]:
        report["ok"] = False
        report["reason"] = "render blocked by validation; deliver cut-plan.json review list instead"
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 4

    rr = render(
        args.video, plan, output, settings, hwaccel=args.hwaccel,
        probe_info=probe_info, fit_1080p=args.fit_1080p, output_width=args.output_width,
    )
    report["render"] = rr
    if not rr["ok"]:
        report["ok"] = False
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 5

    report["verify"] = verify(
        output,
        ev["expected_keep_ms"],
        settings,
        ffprobe_bin=rr.get("ffprobe") or "ffprobe",
        ffmpeg_bin=rr.get("ffmpeg") or "ffmpeg",
        expected_audio_count=rr.get("expected_audio_count"),
        splice_points_ms=(rr.get("time_map") or {}).get("splice_points_ms"),
        fit_1080p=args.fit_1080p,
        output_width=args.output_width,
    )
    report["ok"] = report["verify"]["ok"]
    if report["ok"] and not args.keep_segments and rr.get("segment_dir"):
        cleanup_segments(rr["segment_dir"])

    out = output.parent / "verify.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 6


if __name__ == "__main__":
    sys.exit(main())
