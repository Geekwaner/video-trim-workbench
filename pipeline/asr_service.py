"""Resident GPU ASR service (FunASR paraformer-zh default, faster-whisper fallback).

Features:
  - Resident model instance kept in VRAM across all videos (zero cold-start per clip)
  - FunASR SeACo-Paraformer (`paraformer-zh` + `fsmn-vad` + `ct-punc`) with native
    word/sentence millisecond timestamps and e-commerce hotword biasing
  - Atomic disk cache (audio SHA256 + backend/model/device/hotwords, tempfile + os.replace)
  - Compact `transcript.json` format (utterance + word spans, no bloated 16s per-word context)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import tempfile
import threading
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import PipelineConfig
from .logging_hub import emit
from .models import Utterance, WordSpan


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    )
    try:
        with tmp:
            json.dump(payload, tmp, ensure_ascii=False, indent=2)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class BaseASRService:
    backend_name: str = "base"

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._cache_dir = cfg.cache_root / "asr_cache"

    def _cache_path(self, wav_path: Path, extra_tag: Dict[str, Any]) -> Path:
        meta = json.dumps(extra_tag, sort_keys=True, ensure_ascii=False).encode("utf-8")
        key = hashlib.sha256(meta + _file_sha256(wav_path).encode("ascii")).hexdigest()
        return self._cache_dir / f"{key}.json"

    def _load_cache(self, path: Path) -> Optional[List[Utterance]]:
        if not self.cfg.asr_cache_enabled or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            utts = []
            for u in data.get("utterances", []):
                words = [WordSpan(**w) for w in u.get("words", [])]
                utts.append(Utterance(
                    utterance_id=u["utterance_id"],
                    start_ms=int(u["start_ms"]),
                    end_ms=int(u["end_ms"]),
                    text=str(u["text"]),
                    words=words,
                ))
            return utts
        except Exception:
            return None

    def _save_cache(self, path: Path, utterances: List[Utterance]) -> None:
        if not self.cfg.asr_cache_enabled:
            return
        try:
            _atomic_write_json(path, {"utterances": [u.to_dict() for u in utterances]})
        except OSError:
            pass

    def transcribe_wav(self, wav_path: Path, start_offset_ms: int = 0) -> Tuple[List[Utterance], str]:
        raise NotImplementedError

    def transcribe_all_tracks(
        self,
        audio_wavs: Dict[str, str],
        probe_info: Dict[str, Any],
        out_path: Path,
        *,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Transcribe every confirmed audio track and write compact transcript.json."""
        audio_tracks = list(probe_info.get("audio_tracks") or [])
        emit("asr", f"{self.backend_name} · {len(audio_tracks)} 条音轨")
        if not audio_tracks:
            rep = {
                "status": "no_audio_tracks",
                "backend": self.backend_name,
                "tracks": [],
                "note": "confirmed by ffprobe; do not infer from ASR failure",
            }
            _atomic_write_json(out_path, rep)
            return rep

        audio_starts = probe_info.get("audio_start_times_ms") or {}
        video_start = int(probe_info.get("video_start_time_ms") or 0)
        results = []
        orig_cache = self.cfg.asr_cache_enabled
        if not use_cache:
            self.cfg.asr_cache_enabled = False
        try:
            for tid in audio_tracks:
                wav_str = audio_wavs.get(tid)
                if not wav_str or not Path(wav_str).is_file():
                    results.append({"track_id": tid, "status": "extract_failed", "utterances": []})
                    continue
                # Offset audio timestamps relative to video start_time if streams differ
                rel_offset_ms = int(audio_starts.get(tid, 0)) - video_start
                try:
                    utts, cache_state = self.transcribe_wav(Path(wav_str), start_offset_ms=rel_offset_ms)
                    results.append({
                        "track_id": tid,
                        "status": "ok",
                        "cache": cache_state,
                        "utterances": [u.to_dict() for u in utts],
                    })
                except Exception as exc:
                    emit("asr", f"{tid} 转写失败：{exc}", "ERROR")
                    results.append({
                        "track_id": tid,
                        "status": "failed",
                        "reason": str(exc),
                        "utterances": [],
                    })
        finally:
            self.cfg.asr_cache_enabled = orig_cache

        all_ok = bool(results) and all(t.get("status") == "ok" for t in results)
        rep = {
            "status": "ok" if all_ok else "incomplete",
            "backend": self.backend_name,
            "tracks": results,
        }
        _atomic_write_json(out_path, rep)
        return rep


class FunASRService(BaseASRService):
    """Resident FunASR SeACo-Paraformer (paraformer-zh + fsmn-vad + ct-punc)."""

    backend_name = "funasr"

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__(cfg)
        self._model = None
        self._resolved_device: Optional[str] = None

    def _resolve_device(self) -> str:
        if self.cfg.asr_device != "auto":
            return self.cfg.asr_device
        try:
            import torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from funasr import AutoModel  # type: ignore
            self._resolved_device = self._resolve_device()
            self._model = AutoModel(
                model=self.cfg.funasr_model,
                vad_model=self.cfg.funasr_vad_model,
                punc_model=self.cfg.funasr_punc_model,
                vad_kwargs={
                    "max_single_segment_time": self.cfg.funasr_max_single_segment_time,
                    "speech_noise_thres": self.cfg.funasr_speech_noise_thres,
                },
                device=self._resolved_device,
                disable_update=True,
            )
            return self._model

    @staticmethod
    def _parse_funasr_output(res: Any, start_offset_ms: int = 0) -> List[Utterance]:
        if not res:
            return []
        item = res[0] if isinstance(res, list) else res
        if not isinstance(item, dict):
            return []

        utterances: List[Utterance] = []
        sent_info = item.get("sentence_info") or []
        if sent_info:
            for idx, sent in enumerate(sent_info, start=1):
                text = str(sent.get("text") or "").strip()
                if not text:
                    continue
                s_ms = max(0, int(sent.get("start", 0)) + start_offset_ms)
                e_ms = max(s_ms + 1, int(sent.get("end", s_ms + 1)) + start_offset_ms)
                ts_pairs = sent.get("timestamp") or []
                words: List[WordSpan] = []
                # Align character/token timestamps with non-punctuation characters
                clean_chars = [c for c in text if not c.isspace()]
                if ts_pairs and len(ts_pairs) == len(clean_chars):
                    for ch, pair in zip(clean_chars, ts_pairs):
                        ws = max(0, int(pair[0]) + start_offset_ms)
                        we = max(ws + 1, int(pair[1]) + start_offset_ms)
                        words.append(WordSpan(text=ch, start_ms=ws, end_ms=we))
                elif ts_pairs:
                    # Best-effort alignment when punctuation was inserted by ct-punc
                    no_punc = [c for c in clean_chars if c.isalnum()]
                    for ch, pair in zip(no_punc, ts_pairs):
                        ws = max(0, int(pair[0]) + start_offset_ms)
                        we = max(ws + 1, int(pair[1]) + start_offset_ms)
                        words.append(WordSpan(text=ch, start_ms=ws, end_ms=we))
                utterances.append(Utterance(
                    utterance_id=f"U{idx:03d}",
                    start_ms=s_ms,
                    end_ms=e_ms,
                    text=text,
                    words=words,
                ))
            return utterances

        # Fallback if sentence_info is absent: use raw text + timestamp pairs
        text = str(item.get("text") or "").strip()
        ts_pairs = item.get("timestamp") or []
        if text and ts_pairs:
            s_ms = max(0, int(ts_pairs[0][0]) + start_offset_ms)
            e_ms = max(s_ms + 1, int(ts_pairs[-1][1]) + start_offset_ms)
            no_punc = [c for c in text if c.isalnum()]
            words = [
                WordSpan(
                    text=ch,
                    start_ms=max(0, int(pair[0]) + start_offset_ms),
                    end_ms=max(1, int(pair[1]) + start_offset_ms),
                )
                for ch, pair in zip(no_punc, ts_pairs)
            ]
            utterances.append(Utterance(
                utterance_id="U001", start_ms=s_ms, end_ms=e_ms, text=text, words=words
            ))
        return utterances

    def transcribe_wav(self, wav_path: Path, start_offset_ms: int = 0) -> Tuple[List[Utterance], str]:
        hotword_str = " ".join(self.cfg.funasr_hotwords)
        cpath = self._cache_path(wav_path, {
            "v": 1,
            "backend": "funasr",
            "model": self.cfg.funasr_model,
            "vad": self.cfg.funasr_vad_model,
            "punc": self.cfg.funasr_punc_model,
            "thres": self.cfg.funasr_speech_noise_thres,
            "hotword": hotword_str,
            "offset": start_offset_ms,
        })
        cached = self._load_cache(cpath)
        if cached is not None:
            return cached, "hit"

        model = self._ensure_model()
        with self._lock:
            res = model.generate(
                input=str(wav_path),
                hotword=hotword_str,
                sentence_timestamp=True,
                batch_size_s=self.cfg.funasr_batch_size_s,
            )
        utts = self._parse_funasr_output(res, start_offset_ms=start_offset_ms)
        self._save_cache(cpath, utts)
        return utts, "stored" if self.cfg.asr_cache_enabled else "disabled"


class FasterWhisperService(BaseASRService):
    """Fallback resident faster-whisper backend."""

    backend_name = "faster_whisper"

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__(cfg)
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel  # type: ignore
            from engines._runtime import cached_model_path, prepare_cuda_runtime, select_asr_device
            if self.cfg.asr_device == "cuda:0":
                prepare_cuda_runtime()
                device, compute_type = "cuda", "float16"
            else:
                mode = "cpu" if self.cfg.asr_device == "cpu" else self.cfg.hwaccel
                device, compute_type, _ = select_asr_device(hwaccel_mode=mode)
            mpath = cached_model_path(self.cfg.whisper_model) or self.cfg.whisper_model
            self._model = WhisperModel(str(mpath), device=device, compute_type=compute_type)
            return self._model

    def transcribe_wav(self, wav_path: Path, start_offset_ms: int = 0) -> Tuple[List[Utterance], str]:
        cpath = self._cache_path(wav_path, {
            "v": 1,
            "backend": "faster_whisper",
            "model": self.cfg.whisper_model,
            "lang": self.cfg.whisper_language,
            "vad": self.cfg.whisper_vad_filter,
            "vad_thres": self.cfg.whisper_vad_threshold,
            "prompt": self.cfg.whisper_initial_prompt,
            "offset": start_offset_ms,
        })
        cached = self._load_cache(cpath)
        if cached is not None:
            return cached, "hit"

        model = self._ensure_model()
        with self._lock:
            kwargs: Dict[str, Any] = {
                "language": self.cfg.whisper_language,
                "word_timestamps": True,
                "vad_filter": self.cfg.whisper_vad_filter,
                "initial_prompt": self.cfg.whisper_initial_prompt,
            }
            if self.cfg.whisper_vad_filter:
                kwargs["vad_parameters"] = {"threshold": self.cfg.whisper_vad_threshold}
            # The preprocessor already emits mono PCM16 at Whisper's native rate.
            # Feed samples directly to avoid a second decode (and PyAV version coupling).
            import numpy as np
            with wave.open(str(wav_path), "rb") as stream:
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
                    raise ValueError("Whisper 输入必须为单声道 16 kHz PCM16")
                pcm = stream.readframes(stream.getnframes())
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            segments, _ = model.transcribe(audio, **kwargs)
            seg_list = list(segments)

        utts: List[Utterance] = []
        for idx, seg in enumerate(seg_list, start=1):
            text = (seg.text or "").strip()
            if not text:
                continue
            words = [
                WordSpan(
                    text=w.word,
                    start_ms=max(0, int(round(w.start * 1000)) + start_offset_ms),
                    end_ms=max(1, int(round(w.end * 1000)) + start_offset_ms),
                )
                for w in (seg.words or [])
            ]
            s_ms = max(0, int(round(seg.start * 1000)) + start_offset_ms)
            e_ms = max(s_ms + 1, int(round(seg.end * 1000)) + start_offset_ms)
            utts.append(Utterance(
                utterance_id=f"U{idx:03d}", start_ms=s_ms, end_ms=e_ms, text=text, words=words
            ))
        self._save_cache(cpath, utts)
        return utts, "stored" if self.cfg.asr_cache_enabled else "disabled"


def resolve_asr(cfg: PipelineConfig) -> tuple[PipelineConfig, str]:
    """Use a local fallback only when the preferred backend/model isn't installed."""
    from engines._runtime import cached_model_path

    if cfg.asr_backend == "funasr":
        missing = [m for m in ("funasr", "torch", "torchaudio", "modelscope")
                   if importlib.util.find_spec(m) is None]
        if not missing:
            return cfg, ""
        reason = "未安装 " + "、".join(missing)
    else:
        if cached_model_path(cfg.whisper_model):
            return cfg, ""
        reason = f"本地未找到 Whisper {cfg.whisper_model}"

    if importlib.util.find_spec("faster_whisper") is not None:
        for model in (cfg.whisper_model, "base"):
            if cached_model_path(model):
                effective = replace(cfg, asr_backend="faster_whisper", whisper_model=model, asr_device="cpu")
                return effective, f"{reason}，已切换至本地 faster-whisper {model}（CPU）"
    return cfg, ""


def create_asr_service(cfg: PipelineConfig) -> BaseASRService:
    cfg, note = resolve_asr(cfg)
    if note:
        emit("asr", note, "WARN")
    if cfg.asr_backend == "faster_whisper":
        return FasterWhisperService(cfg)
    return FunASRService(cfg)
