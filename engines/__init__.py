"""Hardened low-level media engines for the 2000/day trimming pipeline.

Reuses and hardens the core logic from remove-commerce-overlays/scripts/
without modifying the original skill folder.
"""
from ._runtime import (
    CACHE_DIR,
    HWACCEL_MODES,
    NvencSlotLock,
    detect_gpus,
    ffmpeg_candidates,
    resolve_ffmpeg_pair,
    select_asr_device,
    select_video_encoder,
)
from .probe import check_deps, probe_video
from .cut import (
    build_time_map,
    complement,
    evaluate_plan,
    load_settings,
    map_cleaned_interval_to_source,
    merge,
    render,
    selftest,
    verify,
)

__all__ = [
    "CACHE_DIR",
    "HWACCEL_MODES",
    "NvencSlotLock",
    "build_time_map",
    "check_deps",
    "complement",
    "detect_gpus",
    "evaluate_plan",
    "ffmpeg_candidates",
    "load_settings",
    "map_cleaned_interval_to_source",
    "merge",
    "probe_video",
    "render",
    "resolve_ffmpeg_pair",
    "select_asr_device",
    "select_video_encoder",
    "selftest",
    "verify",
]
