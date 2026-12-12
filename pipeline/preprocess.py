"""Single-pass video preprocessing, v1.5.0 overlay_watch flash radar, corner-aware dedup,
and zero-overlap Contact Sheet generation.

Absorbs v1.5.0 precision improvements:
  - Exact Fraction-based integer PTS + time_base parsing (no pts_time float rounding drift)
  - Zero-interpolation `select` sampling filter (-copyts -start_at_zero -fps_mode passthrough)
  - 12fps 160x160 8x8-block streaming `overlay_watch` flash radar (zero disk I/O)
Adds 2000/day pipeline Contact Sheet spec:
  - Independent 36px pure-black top Header Bar per cell (#1 f000012 | 8000ms) -> ZERO corner occlusion
  - 6px pure-white grid divider preventing cross-cell hallucination
  - JPEG quality=88, subsampling=0 (4:4:4 chroma for sharp yellow/red price tags)
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from engines._runtime import resolve_ffmpeg_pair
from .config import PipelineConfig
from .models import FrameRecord, OverlayWindow, SheetCell, SheetMeta

_INFO_RE = None
_BASE_RE = None
_PTS_RE = None


def _init_regexes():
    global _INFO_RE, _BASE_RE, _PTS_RE
    if _INFO_RE is None:
        import re
        _INFO_RE = re.compile(r"\[showinfo@(\w+) @ [^]]+\]\s+(.*)")
        _BASE_RE = re.compile(r"config in time_base:\s*(\d+)/(\d+)")
        _PTS_RE = re.compile(r"n:\s*(\d+)\s+pts:\s*(-?\d+)\b")


def parse_showinfo_timestamps(log: str, names: Sequence[str]) -> Dict[str, List[int]]:
    """Parse exact integer PTS * time_base -> milliseconds per named showinfo branch."""
    _init_regexes()
    bases: Dict[str, Fraction] = {}
    stamps: Dict[str, List[int]] = {name: [] for name in names}
    for name, line in _INFO_RE.findall(log):
        if name not in stamps:
            continue
        m_base = _BASE_RE.search(line)
        if m_base:
            bases[name] = Fraction(int(m_base[1]) * 1000, int(m_base[2]))
        m_pts = _PTS_RE.match(line)
        if m_pts:
            if name not in bases or int(m_pts[1]) != len(stamps[name]):
                raise ValueError(f"missing/discontinuous showinfo for {name}")
            ms = int(round(int(m_pts[2]) * bases[name]))
            if stamps[name] and ms <= stamps[name][-1]:
                raise ValueError(f"non-increasing frame timestamps for {name}: {ms} <= {stamps[name][-1]}")
            stamps[name].append(ms)
    return stamps


def sample_filter(fps: float, start_ms: int = 0) -> str:
    """Select first real frame in each bin without inventing or duplicating PTS."""
    period = f"floor(({{}}-{start_ms / 1000:.6f})*{fps}+0.000001)"
    return (
        "select='isnan(prev_selected_t)+gt("
        + period.format("t")
        + ","
        + period.format("prev_selected_t")
        + ")'"
    )


def _scale_filter(max_width: int) -> str:
    return f"scale='min(iw,{max_width})':-2," if max_width > 0 else ""


# ---------- v1.5.0 8x8 block overlay_watch flash radar (stdlib only) ----------

_LIGHT_LUT = bytes(1 if x >= 192 else 2 if x < 64 else 0 for x in range(256))
_WATCH_SIDE = 160
_WATCH_BLOCK = 20


def patch_signatures(raw: bytes) -> List[int]:
    """Quantize 160x160 RGB24 into 64 (8x8) high-contrast patch bit-signatures."""
    quant = raw.translate(_LIGHT_LUT)
    stride = _WATCH_SIDE * 3
    span = _WATCH_BLOCK * 3
    sigs: List[int] = []
    for y in range(0, _WATCH_SIDE, _WATCH_BLOCK):
        rows = [quant[i : i + stride] for i in range(y * stride, (y + _WATCH_BLOCK) * stride, stride)]
        for x in range(0, stride, span):
            sigs.append(int.from_bytes(b"".join(row[x : x + span] for row in rows), "little"))
    return sigs


def detect_flash_windows_from_frames(
    raw_frames: Sequence[bytes],
    pts_list: Sequence[int],
    fps: float,
    max_flash_ms: int = 1000,
    min_changed_pixels: int = 10,
    duration_ms: Optional[int] = None,
) -> List[OverlayWindow]:
    """Pure-function core of overlay_watch (also directly unit-testable)."""
    limit = math.ceil(fps * max_flash_ms / 1000.0)
    threshold = min_changed_pixels * 3
    num_blocks = (_WATCH_SIDE // _WATCH_BLOCK) ** 2
    pending: Dict[int, Tuple[int, int, int]] = {}
    events: Dict[Tuple[int, Optional[int]], List[int]] = {}
    quiet = [0] * num_blocks
    recent = [(0, 0)] * num_blocks
    settling: Dict[int, Tuple[int, int]] = {}
    prev: Optional[List[int]] = None

    for count, raw in enumerate(raw_frames):
        now = patch_signatures(raw)
        if prev is not None:
            for k, (a, b) in enumerate(zip(prev, now)):
                delta = (a ^ b).bit_count()
                before = quiet[k]
                spike = delta >= max(4 * threshold, 3 * max(recent[k]))
                recent[k] = (recent[k][1], delta)
                quiet[k] = before + 1 if delta < threshold else 0
                if k in settling:
                    first, end = settling.pop(k)
                    if delta < threshold:
                        events.setdefault((first, end), []).append(k)
                if k in pending:
                    first, ref, change = pending[k]
                    if count - first > limit:
                        del pending[k]
                    elif (ref ^ b).bit_count() <= change // 4:
                        settling[k] = (first, count)
                        del pending[k]
                        continue
                    elif delta > max(threshold, change // 4):
                        # Sustained motion is poor evidence of a static overlay sticker
                        del pending[k]
                if delta >= threshold and k not in pending and (before >= min(2, count - 1) or spike):
                    pending[k] = (count, a, delta)
        prev = now

    total = len(raw_frames)
    for k, timespan in settling.items():
        events.setdefault(timespan, []).append(k)
    for k, (start, _, _) in pending.items():
        if total - start <= limit:
            events.setdefault((start, None), []).append(k)

    windows: List[OverlayWindow] = []
    for (a, b), blocks in sorted(events.items(), key=lambda item: item[0][0]):
        if a >= len(pts_list):
            continue
        end = pts_list[b] if (b is not None and b < len(pts_list)) else pts_list[-1] + round(1000 / fps)
        if duration_ms:
            end = min(end, duration_ms)
        if end - pts_list[a] > max_flash_ms + 1:
            continue
        if windows and pts_list[a] <= windows[-1].end_ms:
            windows[-1].end_ms = max(windows[-1].end_ms, end)
            windows[-1].blocks = sorted(set(windows[-1].blocks + blocks))
        else:
            windows.append(OverlayWindow(start_ms=pts_list[a], end_ms=end, blocks=sorted(set(blocks))))
    return windows


# ---------- Corner-aware static frame deduplication ----------

def deduplicate_frames(
    frames: List[FrameRecord],
    duration_ms: int,
    *,
    enabled: bool = True,
    max_span_ms: int = 1500,
    full_mse_thres: float = 12.0,
    corner_maxdiff_thres: float = 28.0,
) -> List[FrameRecord]:
    """Merge adjacent near-identical frames while protecting all 4 corners from sticker pop-ins."""
    if not frames:
        return []
    ordered = sorted(frames, key=lambda f: f.pts_ms)

    # Step 1: drop fps frame if a scene frame is within 150ms
    dedup_near: List[FrameRecord] = []
    for f in ordered:
        if dedup_near and abs(f.pts_ms - dedup_near[-1].pts_ms) < 150:
            if f.source == "scene" and dedup_near[-1].source != "scene":
                dedup_near[-1] = f
            continue
        dedup_near.append(f)

    # Assign initial cover intervals
    for i, f in enumerate(dedup_near):
        f.cover_start_ms = f.pts_ms
        nxt = dedup_near[i + 1].pts_ms if i + 1 < len(dedup_near) else max(duration_ms, f.pts_ms + 1)
        f.cover_end_ms = max(f.cover_start_ms + 1, nxt)

    if not enabled or len(dedup_near) <= 1:
        return dedup_near

    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return dedup_near

    def _thumb(path: str):
        with Image.open(path) as im:
            g = im.convert("L").resize((64, 112), Image.Resampling.BILINEAR)
            return np.asarray(g, dtype=np.float32)

    kept: List[FrameRecord] = []
    prev_arr = None
    for f in dedup_near:
        if not f.path or not Path(f.path).is_file():
            kept.append(f)
            prev_arr = None
            continue
        arr = _thumb(f.path)
        if kept and prev_arr is not None and f.source != "scene":
            span = f.cover_end_ms - kept[-1].cover_start_ms
            if span <= max_span_ms:
                diff = np.abs(arr - prev_arr)
                full_mse = float(np.mean(diff ** 2))
                h, w = diff.shape
                ch, cw = h // 4, w // 4
                corners = [
                    diff[:ch, :cw],
                    diff[:ch, w - cw :],
                    diff[h - ch :, :cw],
                    diff[h - ch :, w - cw :],
                ]
                corner_max = max(float(np.percentile(c, 98)) for c in corners)
                if full_mse < full_mse_thres and corner_max < corner_maxdiff_thres:
                    kept[-1].cover_end_ms = max(kept[-1].cover_end_ms, f.cover_end_ms)
                    continue
        kept.append(f)
        prev_arr = arr
    return kept


# ---------- Single-pass coarse preprocess ----------

@dataclass
class PreprocessResult:
    frames: List[FrameRecord]
    dedup_frames: List[FrameRecord]
    sheets: List[SheetMeta]
    overlay_windows: List[OverlayWindow]
    audio_wavs: Dict[str, str] = field(default_factory=dict)
    grid_used: Tuple[int, int] = (3, 2)


def parse_grid(grid_str: str) -> Tuple[int, int]:
    parts = grid_str.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid string: {grid_str!r} (expected e.g. '3x2')")
    cols, rows = int(parts[0]), int(parts[1])
    if cols <= 0 or rows <= 0:
        raise ValueError(f"Grid dimensions must be positive: {grid_str!r}")
    return cols, rows


def run_coarse_preprocess(
    video: str | Path,
    probe_info: Dict[str, Any],
    work_dir: Path,
    cfg: PipelineConfig,
    *,
    grid_override: Optional[str] = None,
) -> PreprocessResult:
    """Single FFmpeg decode: coarse timed frames + scene frames + 12fps overlay_watch + audio WAVs."""
    ffmpeg_bin, _, _ = resolve_ffmpeg_pair()
    video_str = str(video)
    duration_ms = int(probe_info.get("source_duration_ms") or 0)
    audio_tracks = list(probe_info.get("audio_tracks") or [])
    is_portrait = bool(probe_info.get("is_portrait", True))

    frames_dir = work_dir / "coarse_frames"
    sheets_dir = work_dir / "coarse_sheets"
    frames_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    use_scene = cfg.scene_threshold > 0
    use_watch = cfg.overlay_watch_enabled
    n_branches = 1 + (1 if use_scene else 0) + (1 if use_watch else 0)

    graph = f"[0:V:0]split={n_branches}"
    labels = ["[b_fps]"]
    if use_scene:
        labels.append("[b_sc]")
    if use_watch:
        labels.append("[b_watch]")
    graph += "".join(labels)

    # Branch 1: zero-interpolation coarse timed frames
    graph += (
        f";[b_fps]{sample_filter(cfg.coarse_fps)},{_scale_filter(480)}"
        "showinfo@fps=checksum=0[o_fps]"
    )
    branch_names = ["fps"]

    # Branch 2: scene-change frames (primed with eq(n,0) to prevent empty-stream encoder error)
    if use_scene:
        graph += (
            f";[b_sc]{_scale_filter(480)}select='eq(n,0)+gt(scene,{cfg.scene_threshold})',"
            "showinfo@scene=checksum=0[o_scene]"
        )
        branch_names.append("scene")

    # Branch 3: 12fps 160x160 RGB24 flash radar (streamed to stdout, zero disk I/O)
    if use_watch:
        graph += (
            f";[b_watch]{sample_filter(cfg.overlay_watch_fps)},"
            f"scale={_WATCH_SIDE}:{_WATCH_SIDE}:flags=area,format=rgb24,"
            "showinfo@watch=checksum=0[o_watch]"
        )
        branch_names.append("watch")

    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostdin", "-nostats", "-y",
        "-copyts", "-start_at_zero", "-i", video_str,
        "-filter_complex", graph,
        "-map", "[o_fps]", "-an", "-fps_mode", "passthrough",
        "-start_number", "0", "-q:v", "4", "-strict", "-2",
        str(frames_dir / "fps_%08d.jpg"),
    ]
    if use_scene:
        cmd += [
            "-map", "[o_scene]", "-an", "-fps_mode", "passthrough",
            "-start_number", "0", "-q:v", "4", "-strict", "-2",
            str(frames_dir / "scene_%08d.jpg"),
        ]

    # Audio WAV extraction in the exact same decode pass
    audio_wavs: Dict[str, str] = {}
    for i, tid in enumerate(audio_tracks):
        wav_path = work_dir / f"audio_{tid.replace(':', '')}.wav"
        audio_wavs[tid] = str(wav_path)
        cmd += [
            "-map", f"0:a:{i}", "-vn", "-ac", "1", "-ar", "16000",
            "-acodec", "pcm_s16le", str(wav_path),
        ]

    if use_watch:
        cmd += ["-map", "[o_watch]", "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]

    timeout_sec = int(cfg.subprocess_timeouts_sec.get("extract", 120))
    watch_raw_frames: List[bytes] = []
    frame_bytes = _WATCH_SIDE * _WATCH_SIDE * 3

    with tempfile.TemporaryFile() as errlog:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE if use_watch else subprocess.DEVNULL, stderr=errlog)
        try:
            if use_watch and proc.stdout is not None:
                while True:
                    chunk = proc.stdout.read(frame_bytes)
                    if not chunk:
                        break
                    if len(chunk) != frame_bytes:
                        proc.kill()
                        raise ValueError("truncated overlay_watch thumbnail frame")
                    watch_raw_frames.append(chunk)
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise TimeoutError(f"coarse preprocess ffmpeg timeout ({timeout_sec}s)")
        errlog.seek(0)
        stderr_text = errlog.read().decode("utf-8", "replace")

    if proc.returncode != 0:
        raise RuntimeError("coarse preprocess ffmpeg failed: " + stderr_text[-800:])

    stamps = parse_showinfo_timestamps(stderr_text, branch_names)
    raw_records: List[FrameRecord] = []

    fps_files = sorted(frames_dir.glob("fps_*.jpg"))
    if len(fps_files) != len(stamps["fps"]):
        raise ValueError(f"fps frame count mismatch: files={len(fps_files)} vs pts={len(stamps['fps'])}")
    for idx, (ms, fp) in enumerate(zip(stamps["fps"], fps_files)):
        raw_records.append(FrameRecord(
            frame_id=f"f{idx:06d}", file=fp.name, pts_ms=ms, source="fps", path=str(fp)
        ))

    if use_scene:
        sc_files = sorted(frames_dir.glob("scene_*.jpg"))
        if len(sc_files) != len(stamps["scene"]):
            raise ValueError(f"scene frame count mismatch: files={len(sc_files)} vs pts={len(stamps['scene'])}")
        # Drop priming frame 0 (duplicate of fps frame 0)
        if sc_files:
            sc_files[0].unlink(missing_ok=True)
        for idx, (ms, fp) in enumerate(zip(stamps["scene"][1:], sc_files[1:]), start=1):
            raw_records.append(FrameRecord(
                frame_id=f"s{idx:06d}", file=fp.name, pts_ms=ms, source="scene", path=str(fp)
            ))

    overlay_windows: List[OverlayWindow] = []
    if use_watch and watch_raw_frames:
        watch_pts = stamps["watch"]
        if len(watch_pts) == len(watch_raw_frames):
            overlay_windows = detect_flash_windows_from_frames(
                watch_raw_frames,
                watch_pts,
                fps=cfg.overlay_watch_fps,
                max_flash_ms=cfg.overlay_watch_max_flash_ms,
                min_changed_pixels=cfg.overlay_watch_min_changed_pixels,
                duration_ms=duration_ms,
            )

    deduped = deduplicate_frames(
        raw_records,
        duration_ms=duration_ms,
        enabled=cfg.dedup_enabled,
        max_span_ms=cfg.dedup_max_span_ms,
        full_mse_thres=cfg.dedup_full_mse_thres,
        corner_maxdiff_thres=cfg.dedup_corner_maxdiff_thres,
    )

    grid_str = grid_override or (cfg.grid_portrait if is_portrait else cfg.grid_landscape)
    cols, rows = parse_grid(grid_str)
    cell_size = tuple(cfg.cell_portrait if is_portrait else cfg.cell_landscape)

    sheets = build_contact_sheets(
        deduped,
        out_dir=sheets_dir,
        prefix="coarse",
        grid=(cols, rows),
        cell_size=cell_size,
        header_px=cfg.header_height_px,
        divider_px=cfg.divider_px,
        jpeg_quality=cfg.jpeg_quality,
    )

    return PreprocessResult(
        frames=raw_records,
        dedup_frames=deduped,
        sheets=sheets,
        overlay_windows=overlay_windows,
        audio_wavs=audio_wavs,
        grid_used=(cols, rows),
    )


# ---------- Contact Sheet builder (independent 36px black Header Bar, zero corner occlusion) ----------

def _load_font(size: int):
    from PIL import ImageFont
    for candidate in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _crop_corner_roi(im, region: str):
    w, h = im.size
    rw, rh = max(1, int(w * 0.45)), max(1, int(h * 0.35))
    if region == "top_left":
        return im.crop((0, 0, rw, rh))
    if region == "top_right":
        return im.crop((w - rw, 0, w, rh))
    if region == "bottom_left":
        return im.crop((0, h - rh, rw, h))
    if region == "bottom_right":
        return im.crop((w - rw, h - rh, w, h))
    return im


def build_contact_sheets(
    frames: Sequence[FrameRecord],
    out_dir: Path,
    prefix: str,
    grid: Tuple[int, int],
    cell_size: Tuple[int, int],
    *,
    header_px: int = 36,
    divider_px: int = 6,
    jpeg_quality: int = 88,
    roi_region: Optional[str] = None,
) -> List[SheetMeta]:
    """Assemble contact sheets with independent top black Header Bars and white dividers."""
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    cols, rows = grid
    cw, ch = cell_size
    per_sheet = cols * rows
    cell_total_h = header_px + ch

    canvas_w = cols * cw + (cols - 1) * divider_px
    canvas_h = rows * cell_total_h + (rows - 1) * divider_px
    font = _load_font(max(14, header_px - 16))
    empty_font = _load_font(24)

    sheets: List[SheetMeta] = []
    if not frames:
        return sheets

    for s_idx in range(0, len(frames), per_sheet):
        chunk = list(frames[s_idx : s_idx + per_sheet])
        sheet_num = s_idx // per_sheet
        sheet_id = f"{prefix}_{sheet_num:03d}"
        img_path = out_dir / f"{sheet_id}.jpg"

        canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        cells: List[SheetCell] = []

        for slot in range(per_sheet):
            r, c = divmod(slot, cols)
            x0 = c * (cw + divider_px)
            y0 = r * (cell_total_h + divider_px)

            if slot < len(chunk):
                fr = chunk[slot]
                cell_idx = slot + 1
                # Independent black top Header Bar (never overlaps video content)
                draw.rectangle([x0, y0, x0 + cw - 1, y0 + header_px - 1], fill=(0, 0, 0))
                tag = f"#{cell_idx} {fr.frame_id} | {fr.pts_ms}ms"
                if roi_region:
                    tag += f" [{roi_region}]"
                draw.text((x0 + 8, y0 + 8), tag, fill=(255, 255, 255), font=font)

                with Image.open(fr.path) as src_im:
                    rgb = src_im.convert("RGB")
                    if roi_region in ("top_left", "top_right", "bottom_left", "bottom_right"):
                        rgb = _crop_corner_roi(rgb, roi_region)
                    fitted = rgb.resize((cw, ch), Image.Resampling.LANCZOS)
                canvas.paste(fitted, (x0, y0 + header_px))

                cells.append(SheetCell(
                    cell_index=cell_idx,
                    frame_id=fr.frame_id,
                    pts_ms=fr.pts_ms,
                    cover_start_ms=fr.cover_start_ms,
                    cover_end_ms=fr.cover_end_ms,
                    source=fr.source,
                    is_roi=bool(roi_region),
                    roi_region=roi_region,
                ))
            else:
                draw.rectangle([x0, y0, x0 + cw - 1, y0 + cell_total_h - 1], fill=(64, 64, 64))
                draw.text((x0 + cw // 2 - 40, y0 + cell_total_h // 2 - 12), "EMPTY", fill=(200, 200, 200), font=empty_font)

        canvas.save(img_path, format="JPEG", quality=jpeg_quality, subsampling=0)
        sheets.append(SheetMeta(sheet_id=sheet_id, grid=(cols, rows), image_path=str(img_path), cells=cells))

    meta_path = out_dir / f"{prefix}_sheet_meta.json"
    meta_path.write_text(
        json.dumps([s.to_dict() for s in sheets], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sheets


# ---------- Stage 0 Early-Exit & Stage 2 / Verify Window Extraction ----------

def extract_early_exit_sheet(
    video: str | Path,
    probe_info: Dict[str, Any],
    work_dir: Path,
    cfg: PipelineConfig,
    fractions: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90),
    prefix: str = "early_exit",
) -> Optional[SheetMeta]:
    """Extract N evenly spaced frames into a single horizontal probe sheet."""
    ffmpeg_bin, _, _ = resolve_ffmpeg_pair()
    duration_ms = int(probe_info.get("source_duration_ms") or 0)
    start_offset_ms = int(probe_info.get("start_time_ms") or 0)
    if duration_ms <= 0:
        return None

    out_dir = work_dir / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: List[FrameRecord] = []

    for idx, frac in enumerate(fractions):
        pts_ms = max(0, min(duration_ms - 50, int(round(duration_ms * frac))))
        seek_s = max(0.0, (pts_ms + start_offset_ms) / 1000.0)
        jpg = out_dir / f"ee_{idx:03d}.jpg"
        cmd = [
            ffmpeg_bin, "-hide_banner", "-nostdin", "-y",
            "-ss", f"{seek_s:.6f}", "-i", str(video),
            "-frames:v", "1", "-q:v", "3", str(jpg),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=20)
        if r.returncode == 0 and jpg.is_file():
            frames.append(FrameRecord(
                frame_id=f"f{idx:06d}", file=jpg.name, pts_ms=pts_ms,
                source="early_exit", cover_start_ms=pts_ms, cover_end_ms=pts_ms + 1, path=str(jpg),
            ))

    if not frames:
        return None
    is_portrait = bool(probe_info.get("is_portrait", True))
    cell_size = (270, 480) if is_portrait else (360, 202)
    sheets = build_contact_sheets(
        frames, out_dir=out_dir, prefix=prefix, grid=(len(frames), 1),
        cell_size=cell_size, header_px=cfg.header_height_px,
        divider_px=cfg.divider_px, jpeg_quality=cfg.jpeg_quality,
    )
    return sheets[0] if sheets else None


def extract_window_sheets(
    video: str | Path,
    probe_info: Dict[str, Any],
    start_ms: int,
    end_ms: int,
    fps: float,
    work_dir: Path,
    prefix: str,
    cfg: PipelineConfig,
    *,
    grid_override: Optional[str] = None,
    roi_region: Optional[str] = None,
) -> List[SheetMeta]:
    """Extract zero-interpolation frames for a bounded time window [start_ms, end_ms) into sheets."""
    ffmpeg_bin, _, _ = resolve_ffmpeg_pair()
    duration_ms = int(probe_info.get("source_duration_ms") or 0)
    s_ms = max(0, int(start_ms))
    e_ms = min(duration_ms, int(end_ms)) if duration_ms > 0 else int(end_ms)
    if e_ms <= s_ms:
        return []

    win_dir = work_dir / prefix
    win_dir.mkdir(parents=True, exist_ok=True)
    # Hybrid input seek with copyts + start_at_zero + exact trim in filtergraph
    pre_s = max(0.0, (s_ms - 2000) / 1000.0)
    vf = (
        f"trim=start={s_ms / 1000:.6f}:end={e_ms / 1000:.6f},"
        f"{sample_filter(fps, s_ms)},{_scale_filter(720)}showinfo@win=checksum=0"
    )
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostdin", "-nostats", "-y",
        "-copyts", "-start_at_zero",
        *(["-ss", f"{pre_s:.6f}"] if pre_s > 0 else []),
        "-i", str(video),
        "-map", "0:V:0", "-an", "-vf", vf,
        "-fps_mode", "passthrough", "-start_number", "0", "-q:v", "3", "-strict", "-2",
        str(win_dir / "w_%06d.jpg"),
    ]
    r = subprocess.run(
        cmd, capture_output=True, text=True, errors="replace",
        timeout=int(cfg.subprocess_timeouts_sec.get("extract", 120)),
    )
    if r.returncode != 0:
        raise RuntimeError(f"window extract ({prefix}) failed: {r.stderr[-600:]}")

    pts_list = parse_showinfo_timestamps(r.stderr, ["win"])["win"]
    files = sorted(win_dir.glob("w_*.jpg"))
    if not pts_list or len(files) != len(pts_list):
        return []

    records: List[FrameRecord] = []
    for idx, (ms, fp) in enumerate(zip(pts_list, files)):
        nxt = pts_list[idx + 1] if idx + 1 < len(pts_list) else e_ms
        records.append(FrameRecord(
            frame_id=f"f{idx:06d}", file=fp.name, pts_ms=ms, source="window",
            cover_start_ms=ms, cover_end_ms=max(ms + 1, nxt), path=str(fp),
        ))

    is_portrait = bool(probe_info.get("is_portrait", True))
    grid_str = grid_override or (cfg.grid_portrait if is_portrait else cfg.grid_landscape)
    cols, rows = parse_grid(grid_str)
    cell_size = tuple(cfg.cell_portrait if is_portrait else cfg.cell_landscape)

    return build_contact_sheets(
        records,
        out_dir=win_dir,
        prefix=prefix,
        grid=(cols, rows),
        cell_size=cell_size,
        header_px=cfg.header_height_px,
        divider_px=cfg.divider_px,
        jpeg_quality=cfg.jpeg_quality,
        roi_region=roi_region,
    )
