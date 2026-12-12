"""Async DeepSeek official OpenAI-compatible API client (deepseek-flash).

Designed for DeepSeek's official account-level concurrency limit (2,500 in-flight
for deepseek-flash):
  - asyncio.Semaphore(max_concurrency) (default 100, ~4% of account cap)
  - Smooth start pacer (max_starts_per_sec) to prevent instantaneous burst 429s
  - AIMD backoff + jitter on HTTP 429 / 5xx
  - Priority ordering (VERIFY > REFINE > AUDIO > COARSE > EARLY_EXIT)
  - Atomic SHA256 disk response cache (zero duplicate billing on resume/re-run)
  - Automatic 1-shot retry with validation error feedback before raising ValidationExhaustedError
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import socket
import ssl
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import PipelineConfig
from .logging_hub import emit, redact


class Priority:
    VERIFY = 0
    REFINE = 1
    AUDIO = 2
    COARSE = 3
    EARLY_EXIT = 4


class ValidationExhaustedError(RuntimeError):
    """Raised when model JSON/anchor validation fails after retry."""


class APIStatusError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def network_problem(exc: Exception) -> Tuple[str, bool]:
    """Return a safe explanation and whether a probe can retry before sending its body."""
    import httpx

    cause = exc
    for _ in range(8):
        if isinstance(cause, ssl.SSLError) or "CERTIFICATE_VERIFY_FAILED" in str(cause):
            return "TLS 握手或证书校验失败，请检查系统时间、证书和代理", False
        if isinstance(cause, socket.gaierror):
            return "域名解析失败，请检查接口地址与 DNS", False
        if isinstance(cause, ConnectionRefusedError):
            return "连接被拒绝，请检查接口地址、端口与代理", False
        cause = cause.__cause__ or cause.__context__
        if cause is None:
            break
    if isinstance(exc, httpx.ProxyError):
        return "代理连接失败，请检查代理设置", False
    if isinstance(exc, httpx.ConnectTimeout):
        return "连接超时，请检查网络与代理", True
    if isinstance(exc, httpx.ConnectError):
        return "未能建立连接，请检查网络、接口地址与代理", True
    if isinstance(exc, httpx.ReadTimeout):
        return "等待响应超时，请求可能已送达", False
    if isinstance(exc, httpx.TimeoutException):
        return "请求超时", False
    return "网络请求失败", False


def _strip_code_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    )
    try:
        with tmp:
            json.dump(payload, tmp, ensure_ascii=False)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class DeepSeekClient:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self._api_key = cfg.deepseek_api_key
        self._endpoint = f"{cfg.deepseek_base_url.rstrip('/')}/v1/chat/completions"
        self._cache_dir = cfg.cache_root / "api_cache"
        self._sem = asyncio.Semaphore(max(1, cfg.deepseek_max_concurrency))
        self._pace_lock = asyncio.Lock()
        self._last_start_ts = 0.0
        self._min_interval = 1.0 / max(1.0, cfg.deepseek_max_starts_per_sec)
        self._client = None

        # Telemetry counters
        self.requests = 0
        self.cache_hits = 0
        self.retries_429 = 0
        self.retries_5xx = 0
        self.validation_retries = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    async def __aenter__(self) -> "DeepSeekClient":
        import httpx  # type: ignore
        limits = httpx.Limits(
            max_connections=self.cfg.deepseek_max_concurrency + 20,
            max_keepalive_connections=min(64, self.cfg.deepseek_max_concurrency),
        )
        self._client = httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(self.cfg.deepseek_timeout_sec),
            limits=limits,
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def stats(self) -> Dict[str, Any]:
        return {
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "retries_429": self.retries_429,
            "retries_5xx": self.retries_5xx,
            "validation_retries": self.validation_retries,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }

    def _compute_cache_key(self, messages: List[Dict[str, Any]], cache_tag: str) -> str:
        payload = json.dumps(
            {
                "model": self.cfg.deepseek_model,
                "temperature": self.cfg.deepseek_temperature,
                "tag": cache_tag,
                "messages": messages,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _load_cache(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.cfg.deepseek_cache_enabled:
            return None
        p = self._cache_dir / f"{key}.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_cache(self, key: str, data: Dict[str, Any]) -> None:
        if not self.cfg.deepseek_cache_enabled:
            return
        try:
            _atomic_write_json(self._cache_dir / f"{key}.json", data)
        except OSError:
            pass

    async def _pace_start(self, priority: int) -> None:
        # Higher priority (lower number) waits less under pacing
        async with self._pace_lock:
            now = time.monotonic()
            delay = self._min_interval * (0.5 if priority <= Priority.REFINE else 1.0)
            wait = (self._last_start_ts + delay) - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_start_ts = time.monotonic()

    async def _raw_chat_completion(
        self, messages: List[Dict[str, Any]], priority: int
    ) -> Tuple[str, Dict[str, int]]:
        if not self._api_key:
            raise RuntimeError(
                f"Missing API key: set environment variable {self.cfg.deepseek_api_key_env}"
            )
        if self._client is None:
            raise RuntimeError("DeepSeekClient must be used inside `async with DeepSeekClient(cfg):`")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.cfg.deepseek_model,
            "messages": messages,
            "temperature": self.cfg.deepseek_temperature,
            "response_format": {"type": "json_object"},
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.deepseek_max_retries + 1):
            await self._pace_start(priority)
            async with self._sem:
                self.requests += 1
                try:
                    resp = await self._client.post(self._endpoint, headers=headers, json=body)
                except Exception as exc:
                    reason, _ = network_problem(exc)
                    retry = (f"，重试 {attempt + 1}/{self.cfg.deepseek_max_retries}"
                             if attempt < self.cfg.deepseek_max_retries else "")
                    emit("deepseek_api", f"{reason}（{type(exc).__name__}）{retry}", "WARN")
                    last_err = exc
                    self.retries_5xx += 1
                    if attempt >= self.cfg.deepseek_max_retries:
                        raise
                    await asyncio.sleep(min(16.0, (2 ** attempt) * 0.8 + random.uniform(0, 0.5)))
                    continue

            if resp.status_code == 200:
                payload = resp.json()
                usage = payload.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                self.prompt_tokens += pt
                self.completion_tokens += ct
                emit("deepseek_api", f"请求完成 · {pt + ct} tokens", "DEBUG", tokens=pt + ct)
                content = payload["choices"][0]["message"]["content"]
                return content, {"prompt_tokens": pt, "completion_tokens": ct}

            if resp.status_code == 429:
                self.retries_429 += 1
                retry_after = resp.headers.get("Retry-After")
                backoff = float(retry_after) if (retry_after and retry_after.isdigit()) else min(
                    20.0, (2 ** attempt) + random.uniform(0.2, 1.0)
                )
                last_err = APIStatusError(429, f"HTTP 429: {redact(resp.text)[:300]}")
                if attempt >= self.cfg.deepseek_max_retries:
                    raise last_err
                emit("deepseek_api", f"HTTP 429 · 重试退避 {backoff:.1f}s", "WARN")
                await asyncio.sleep(backoff)
                continue

            if resp.status_code >= 500:
                self.retries_5xx += 1
                last_err = APIStatusError(resp.status_code, f"HTTP {resp.status_code}: {redact(resp.text)[:300]}")
                if attempt >= self.cfg.deepseek_max_retries:
                    raise last_err
                emit("deepseek_api", f"服务端异常，重试 · HTTP {resp.status_code}", "WARN")
                await asyncio.sleep(min(16.0, (2 ** attempt) * 0.8 + random.uniform(0, 0.5)))
                continue

            raise APIStatusError(resp.status_code, f"DeepSeek API HTTP {resp.status_code}: {redact(resp.text)[:500]}")

        raise last_err or RuntimeError("DeepSeek API request failed")

    async def call_json_with_validation(
        self,
        messages: List[Dict[str, Any]],
        validator: Callable[[Any], Tuple[bool, str]],
        *,
        priority: int = Priority.COARSE,
        cache_tag: str = "",
        use_cache: bool = True,
        format_hint: str = "",
        retry_validation: bool = True,
    ) -> Dict[str, Any]:
        """Call DeepSeek, validate JSON + anchors, retry once with error feedback if invalid."""
        cache_key = self._compute_cache_key(messages, cache_tag)
        if use_cache:
            cached = self._load_cache(cache_key)
            if cached is not None:
                ok, _ = validator(cached)
                if ok:
                    self.cache_hits += 1
                    return cached

        # Formatting reminders do not change detection rules or invalidate validated legacy responses.
        if format_hint:
            system = dict(messages[0], content=messages[0]["content"] + "\n" + format_hint)
            messages = [system, *messages[1:]]
        cur_messages = list(messages)
        last_reason = "unknown"
        for val_attempt in range(2):
            raw_text, _ = await self._raw_chat_completion(cur_messages, priority=priority)
            try:
                parsed = json.loads(_strip_code_fence(raw_text))
            except Exception as exc:
                parsed = None
                ok, reason = False, f"JSON parse error: {exc}"
            else:
                ok, reason = validator(parsed)

            if ok:
                if use_cache:
                    self._save_cache(cache_key, parsed)
                return parsed

            if not retry_validation:
                raise ValidationExhaustedError(reason)
            last_reason = reason
            if val_attempt == 0:
                self.validation_retries += 1
                emit("deepseek_api", f"校验失败，重试 · {reason}", "WARN")
                cur_messages = list(messages) + [
                    {"role": "assistant", "content": raw_text},
                    {
                        "role": "user",
                        "content": (
                            f"上一次输出校验失败：{reason}。"
                            "请严格修正并仅输出合法 JSON，确保所有 cell_index / frame_id / utterance_ids 与输入完全一致。"
                        ),
                    },
                ]

        emit("deepseek_api", f"{cache_tag} 重试后校验仍失败 · {last_reason}", "ERROR")
        raise ValidationExhaustedError(f"Validation failed after retry: {last_reason}")
