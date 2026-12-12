"""Configuration loader merging config/pipeline.yaml + workflow.json (SSOT) + env vars."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIPELINE_YAML = WORKSPACE_ROOT / "config" / "pipeline.yaml"
DEFAULT_WORKFLOW_SSOT = (
    WORKSPACE_ROOT / "remove-commerce-overlays" / "references" / "workflow.json"
)


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        # Fallback: allow JSON-formatted config if PyYAML isn't installed yet
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}


@dataclass
class PipelineConfig:
    workspace_root: Path = WORKSPACE_ROOT
    workflow_ssot_path: Path = DEFAULT_WORKFLOW_SSOT
    output_root: Path = WORKSPACE_ROOT / "runs"
    cache_root: Path = WORKSPACE_ROOT / ".cache" / "pipeline"

    # Loaded SSOT sections from remove-commerce-overlays/references/workflow.json
    workflow_rules: Dict[str, Any] = field(default_factory=dict)
    workflow_settings: Dict[str, Any] = field(default_factory=dict)

    # DeepSeek official OpenAI-compatible API
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    deepseek_api_key_env: str = "DEEPSEEK_API_KEY"
    deepseek_max_concurrency: int = 100
    deepseek_max_starts_per_sec: float = 40.0
    deepseek_timeout_sec: float = 90.0
    deepseek_max_retries: int = 5
    deepseek_temperature: float = 0.0
    deepseek_cache_enabled: bool = True

    # ASR service
    asr_backend: str = "funasr"
    asr_device: str = "auto"
    asr_cache_enabled: bool = True
    funasr_model: str = "paraformer-zh"
    funasr_vad_model: str = "fsmn-vad"
    funasr_punc_model: str = "ct-punc"
    funasr_max_single_segment_time: int = 30000
    funasr_speech_noise_thres: float = 0.45
    funasr_low_energy_fallback_thres: float = 0.30
    funasr_batch_size_s: int = 60
    funasr_hotwords: List[str] = field(default_factory=lambda: [
        "小黄车", "购物车", "购物袋", "运费险", "退货运费险", "赠运费险",
        "退货邮费平台出", "到手价", "券后价", "原价", "现价", "零元购",
        "左下角", "下方链接", "下方下单", "链接在下面", "放在下面了", "左下角自己拍",
    ])
    whisper_model: str = "small"
    whisper_language: str = "zh"
    whisper_vad_filter: bool = True
    whisper_vad_threshold: float = 0.35
    whisper_initial_prompt: str = (
        "小黄车，购物车，购物袋，链接在下面，左下角下单，到手价，券后价，"
        "原价，现价，块，元，运费险，退货运费险，赠运费险，退货邮费平台出。"
    )
    homophone_hints: Dict[str, Any] = field(default_factory=lambda: {
        "insurance_variants": ["运费险", "运费贱", "运费鲜", "运费鞋", "运费嫌", "运辟鞋", "退货邮费平台出"],
        "price_suffix_variants": {"酒": "9", "久": "9"},
        "cart_variants": [
            "小黄车", "放在下面了", "放在小黄车了", "链接在下面", "下面拍",
            "左下角自己拍", "点下方下单", "点下方链接", "下方下单", "点下面购物袋下单", "左下角",
        ],
    })

    # Vision funnel & contact sheet spec
    early_exit_enabled: bool = True
    early_exit_samples: int = 5
    coarse_fps: float = 1.5
    scene_threshold: float = 0.10
    overlay_watch_enabled: bool = True
    overlay_watch_fps: float = 12.0
    overlay_watch_max_flash_ms: int = 1000
    overlay_watch_min_changed_pixels: int = 10
    dedup_enabled: bool = True
    dedup_max_span_ms: int = 1500
    dedup_full_mse_thres: float = 12.0
    dedup_corner_maxdiff_thres: float = 28.0
    grid_portrait: str = "3x2"
    grid_landscape: str = "2x3"
    cell_portrait: List[int] = field(default_factory=lambda: [360, 640])
    cell_landscape: List[int] = field(default_factory=lambda: [540, 304])
    header_height_px: int = 36
    divider_px: int = 6
    jpeg_quality: int = 88
    refine_fps: float = 12.0
    refine_window_pad_ms: int = 1000
    refine_max_expands: int = 2
    verify_splice_pad_ms: int = 1500
    verify_splice_fps: float = 8.0
    verify_full_fps: float = 0.5

    # Plan & render
    min_keep_segment_ms: int = 0
    audio_silence_snap_ms: int = 150
    subtitle_policy: str = "drop_and_log"
    hwaccel: str = "discrete"
    nvenc_max_slots: int = 8
    fit_1080p: bool = False
    output_width: int = 0
    audio_edge_fade_ms: int = 8
    cleanup_work_on_pass: bool = True
    subprocess_timeouts_sec: Dict[str, int] = field(default_factory=lambda: {
        "probe": 15, "extract": 120, "segment": 90, "concat": 60, "decode": 90,
    })

    # Concurrency
    preprocess_workers: int = 6
    asr_workers: int = 2
    render_workers: int = 8
    verify_workers: int = 6
    min_free_disk_gb: int = 20

    @property
    def deepseek_api_key(self) -> str:
        return os.environ.get(self.deepseek_api_key_env, "").strip()


def _resolve_path(raw: str, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def load_config(config_path: Optional[str | Path] = None) -> PipelineConfig:
    from web_ui.secrets_store import load
    load()
    yaml_path = Path(config_path) if config_path else DEFAULT_PIPELINE_YAML
    raw = _load_yaml(yaml_path)
    cfg = PipelineConfig()

    paths = raw.get("paths") or {}
    if paths.get("workflow_ssot"):
        cfg.workflow_ssot_path = _resolve_path(paths["workflow_ssot"], WORKSPACE_ROOT)
    if paths.get("output_root"):
        cfg.output_root = _resolve_path(paths["output_root"], WORKSPACE_ROOT)
    if paths.get("cache_root"):
        cfg.cache_root = _resolve_path(paths["cache_root"], WORKSPACE_ROOT)

    # Env overrides
    if os.environ.get("RCO_OUTPUT_DIR"):
        cfg.output_root = Path(os.environ["RCO_OUTPUT_DIR"]).resolve()
    # Load SSOT workflow.json
    if cfg.workflow_ssot_path == DEFAULT_WORKFLOW_SSOT and not cfg.workflow_ssot_path.is_file():
        sibling = WORKSPACE_ROOT.parent / DEFAULT_WORKFLOW_SSOT.relative_to(WORKSPACE_ROOT)
        if sibling.is_file():
            cfg.workflow_ssot_path = sibling
    if cfg.workflow_ssot_path.is_file():
        ssot = json.loads(cfg.workflow_ssot_path.read_text(encoding="utf-8"))
        cfg.workflow_rules = ssot.get("rules") or {}
        cfg.workflow_settings = ssot.get("settings") or {}

    ds = raw.get("deepseek") or {}
    cfg.deepseek_base_url = (os.getenv("DEEPSEEK_BASE_URL") or ds.get("base_url", cfg.deepseek_base_url)).strip().rstrip("/")
    cfg.deepseek_model = str(ds.get("model", cfg.deepseek_model))
    cfg.deepseek_api_key_env = str(ds.get("api_key_env", cfg.deepseek_api_key_env))
    cfg.deepseek_max_concurrency = int(ds.get("max_concurrency", cfg.deepseek_max_concurrency))
    cfg.deepseek_max_starts_per_sec = float(ds.get("max_starts_per_sec", cfg.deepseek_max_starts_per_sec))
    cfg.deepseek_timeout_sec = float(ds.get("timeout_sec", cfg.deepseek_timeout_sec))
    cfg.deepseek_max_retries = int(ds.get("max_retries", cfg.deepseek_max_retries))
    cfg.deepseek_temperature = float(ds.get("temperature", cfg.deepseek_temperature))
    cfg.deepseek_cache_enabled = bool(ds.get("cache_enabled", cfg.deepseek_cache_enabled))

    asr = raw.get("asr") or {}
    cfg.asr_backend = str(asr.get("backend", cfg.asr_backend)).lower()
    cfg.asr_device = str(asr.get("device", cfg.asr_device))
    cfg.asr_cache_enabled = bool(asr.get("cache_enabled", cfg.asr_cache_enabled))
    fa = asr.get("funasr") or {}
    cfg.funasr_model = str(fa.get("model", cfg.funasr_model))
    cfg.funasr_vad_model = str(fa.get("vad_model", cfg.funasr_vad_model))
    cfg.funasr_punc_model = str(fa.get("punc_model", cfg.funasr_punc_model))
    cfg.funasr_max_single_segment_time = int(fa.get("max_single_segment_time", cfg.funasr_max_single_segment_time))
    cfg.funasr_speech_noise_thres = float(fa.get("speech_noise_thres", cfg.funasr_speech_noise_thres))
    cfg.funasr_low_energy_fallback_thres = float(fa.get("low_energy_fallback_thres", cfg.funasr_low_energy_fallback_thres))
    cfg.funasr_batch_size_s = int(fa.get("batch_size_s", cfg.funasr_batch_size_s))
    if "hotwords" in fa:
        cfg.funasr_hotwords = list(fa["hotwords"])
    fw = asr.get("faster_whisper") or {}
    cfg.whisper_model = str(fw.get("model", cfg.whisper_model))
    cfg.whisper_language = str(fw.get("language", cfg.whisper_language))
    cfg.whisper_vad_filter = bool(fw.get("vad_filter", cfg.whisper_vad_filter))
    cfg.whisper_vad_threshold = float(fw.get("vad_threshold", cfg.whisper_vad_threshold))
    cfg.whisper_initial_prompt = str(fw.get("initial_prompt", cfg.whisper_initial_prompt))
    if asr.get("homophone_hints"):
        cfg.homophone_hints = dict(asr["homophone_hints"])

    vis = raw.get("vision") or {}
    for attr in (
        "early_exit_enabled", "early_exit_samples", "coarse_fps", "scene_threshold",
        "overlay_watch_enabled", "overlay_watch_fps", "overlay_watch_max_flash_ms",
        "overlay_watch_min_changed_pixels", "dedup_enabled", "dedup_max_span_ms",
        "dedup_full_mse_thres", "dedup_corner_maxdiff_thres", "grid_portrait",
        "grid_landscape", "cell_portrait", "cell_landscape", "header_height_px",
        "divider_px", "jpeg_quality", "refine_fps", "refine_window_pad_ms",
        "refine_max_expands", "verify_splice_pad_ms", "verify_splice_fps",
        "verify_full_fps",
    ):
        if attr in vis:
            setattr(cfg, attr, vis[attr])

    pl = raw.get("plan") or {}
    cfg.min_keep_segment_ms = int(pl.get("min_keep_segment_ms", cfg.min_keep_segment_ms))
    cfg.audio_silence_snap_ms = int(pl.get("audio_silence_snap_ms", cfg.audio_silence_snap_ms))
    cfg.subtitle_policy = str(pl.get("subtitle_policy", cfg.subtitle_policy))

    rd = raw.get("render") or {}
    cfg.hwaccel = str(rd.get("hwaccel", cfg.hwaccel))
    cfg.nvenc_max_slots = int(rd.get("nvenc_max_slots", cfg.nvenc_max_slots))
    cfg.fit_1080p = bool(rd.get("fit_1080p", cfg.fit_1080p))
    cfg.output_width = int(rd.get("output_width", cfg.output_width))
    cfg.audio_edge_fade_ms = int(rd.get("audio_edge_fade_ms", cfg.audio_edge_fade_ms))
    cfg.cleanup_work_on_pass = bool(rd.get("cleanup_work_on_pass", cfg.cleanup_work_on_pass))
    if rd.get("subprocess_timeouts_sec"):
        cfg.subprocess_timeouts_sec.update(rd["subprocess_timeouts_sec"])

    cc = raw.get("concurrency") or {}
    for attr in ("preprocess_workers", "asr_workers", "render_workers", "verify_workers", "min_free_disk_gb"):
        if attr in cc:
            setattr(cfg, attr, int(cc[attr]))

    return cfg
