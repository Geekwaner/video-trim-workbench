"""Public configuration allowlist, environment probes and uncached API checks."""

import asyncio
import base64
import importlib.util
import io
import json
import os
import time
from dataclasses import replace

from engines.probe import check_deps
from pipeline.asr_service import resolve_asr
from pipeline.config import WORKSPACE_ROOT
from pipeline.llm_client import (
    APIStatusError,
    DeepSeekClient,
    ValidationExhaustedError,
    network_problem,
)
from pipeline.logging_hub import emit, redact
from pipeline.output_access import output_status, require_writable_output

from . import secrets_store

GRIDS = ("1x1", "2x2", "3x2", "4x2")
FIELDS = {
    "paths.output_root": ("output_root", str),
    "deepseek.base_url": ("deepseek_base_url", str),
    "deepseek.model": ("deepseek_model", str),
    "deepseek.max_concurrency": ("deepseek_max_concurrency", int, 1, 2500),
    "deepseek.max_starts_per_sec": ("deepseek_max_starts_per_sec", float, 1, 2500),
    "asr.backend": ("asr_backend", ("funasr", "faster_whisper")),
    "asr.device": ("asr_device", ("auto", "cuda:0", "cpu")),
    "asr.funasr.speech_noise_thres": ("funasr_speech_noise_thres", float, 0, 1),
    "asr.funasr.hotwords": ("funasr_hotwords", list),
    "asr.homophone_hints.insurance_variants": ("insurance_variants", list),
    "asr.homophone_hints.cart_variants": ("cart_variants", list),
    "asr.homophone_hints.price_suffix_variants": ("price_suffix_variants", dict),
    "render.nvenc_max_slots": ("nvenc_max_slots", int, 1, 128),
    "render.fit_1080p": ("fit_1080p", bool),
    "render.audio_edge_fade_ms": ("audio_edge_fade_ms", int, 0, 1000),
    "render.cleanup_work_on_pass": ("cleanup_work_on_pass", bool),
}


def public(cfg):
    values = {
        k: getattr(cfg, name) if hasattr(cfg, name) else cfg.homophone_hints.get(name, kind())
        for k, (name, kind, *_) in FIELDS.items()
    }
    values["paths.output_root"] = str(cfg.output_root)
    thresholds = (
        "visual_buffer_ms",
        "audio_buffer_ms",
        "merge_gap_ms",
        "review_if_removed_fraction_at_least",
        "max_residual_passes",
    )
    return dict(
        values=values,
        masked_key=secrets_store.mask(cfg.deepseek_api_key),
        grid=cfg.grid_portrait,
        landscape=cfg.grid_landscape,
        hwaccel=cfg.hwaccel,
        rules=cfg.workflow_rules.get("targets", []),
        thresholds={k: cfg.workflow_settings.get(k) for k in thresholds},
        overrides=[
            k
            for k, name in (
                ("paths.output_root", "RCO_OUTPUT_DIR"),
                ("deepseek.base_url", secrets_store.URL),
            )
            if os.getenv(name)
        ],
    )


def validate(key, value):
    if key not in FIELDS:
        raise ValueError("不支持的配置项")
    _, kind, *bounds = FIELDS[key]
    if isinstance(kind, tuple):
        valid = value in kind
    elif kind in (float, int):
        valid = (
            type(value) in ((float, int) if kind == float else (int,))
            and bounds[0] <= value <= bounds[1]
        )
    else:
        valid = type(value) == kind
        if valid and kind in (list, dict, str):
            words = [value] if kind == str else list(value)
            if kind == dict:
                words.extend(value.values())
            valid = all(
                isinstance(w, str) and w.strip() and w == redact(w) and w.isprintable() for w in words
            )
    if not valid:
        raise ValueError(f"配置值无效 · {key}")
    return secrets_store.validate_url(value) if key == "deepseek.base_url" else value


def update(path, changes, grid_only=False):
    try:
        import yaml
    except ImportError:
        raise ValueError("请先安装 PyYAML · python -m pip install PyYAML") from None
    source = path.read_text(encoding="utf-8") if path.exists() else ""
    raw = yaml.safe_load(source) or {}
    if grid_only:
        if changes.get("grid") not in GRIDS:
            raise ValueError("网格无效")
        changes = {"vision.grid_portrait": changes["grid"]}
    else:
        changes = {key: validate(key, value) for key, value in changes.items()}
        if "paths.output_root" in changes:
            if os.getenv("RCO_OUTPUT_DIR"):
                raise ValueError("当前输出目录由环境变量 RCO_OUTPUT_DIR 指定，请先取消覆盖。")
            require_writable_output(WORKSPACE_ROOT / changes["paths.output_root"])
    # Patch existing YAML nodes only, preserving comments and hand-tuned sections.
    tree = yaml.compose(source)
    replacements = []
    for key, value in changes.items():
        node, target = raw, tree
        *parts, leaf = key.split(".")
        for part in parts:
            node = node.setdefault(part, {})
        node[leaf] = value
        for part in [*parts, leaf]:
            if not isinstance(target, yaml.MappingNode):
                target = None
                break
            target = next((v for k, v in target.value if k.value == part), None)
        if target:
            start, end = target.start_mark.index, target.end_mark.index
            end = start + len(source[start:end].rstrip())
            replacements.append((start, end, json.dumps(value, ensure_ascii=False)))
    for start, end, text in sorted(replacements, reverse=True):
        source = source[:start] + text + source[end:]
    try:
        preserved = yaml.safe_load(source) == raw
    except yaml.YAMLError:
        preserved = False
    if not preserved:
        source = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False, width=120)
    secrets_store.atomic_write(path, source)


def environment(cfg):
    deps = check_deps()
    effective, note = resolve_asr(cfg)
    gpu = deps.get("gpu_acceleration", {})
    checks = {
        "Python": (deps["python_ok"], "安装 Python 3.10+"),
        "FFmpeg": (deps["ok"], "winget install Gyan.FFmpeg 或 sudo apt install ffmpeg"),
        "GPU NVENC": (
            gpu.get("selected_encoder") == "h264_nvenc" and gpu.get("hardware_render"),
            "检查 NVIDIA 驱动或切换到 CPU",
        ),
        "FunASR": (deps["funasr"] != "MISSING", "python -m pip install -r requirements-pipeline.txt"),
        "API Key": (bool(cfg.deepseek_api_key), "请保存 DeepSeek 密钥"),
        "workflow.json": (cfg.workflow_ssot_path.is_file(), "检查 paths.workflow_ssot"),
    }
    packages = {
        "httpx": "httpx[http2]",
        "h2": "httpx[http2]",
        "PIL": "Pillow",
        "numpy": "numpy",
        "yaml": "PyYAML",
        "psutil": "psutil",
    }
    if effective.asr_backend == "faster_whisper":
        packages["faster_whisper"] = "faster-whisper"
    else:
        packages.update(torch="torch", torchaudio="torchaudio", modelscope="modelscope")
    for mod, package in packages.items():
        checks[mod] = (importlib.util.find_spec(mod) is not None, f"python -m pip install {package}")
    result = {k: dict(ok=bool(ok), hint="" if ok else hint) for k, (ok, hint) in checks.items()}
    if effective.asr_backend == "faster_whisper":
        result["ASR"] = dict(
            ok=result["faster_whisper"]["ok"],
            label="Whisper",
            hint=note or result["faster_whisper"]["hint"] or f"faster-whisper {effective.whisper_model}",
        )
    else:
        ready = all(result[name]["ok"] for name in ("FunASR", "torch", "torchaudio", "modelscope"))
        result["ASR"] = dict(ok=ready, label="FunASR", hint="" if ready else "请检查 FunASR 及依赖")
    result["输出目录写入"] = output_status(cfg.output_root)
    return result


async def _probe_api(client, label, content, expected):
    import httpx

    # Only retry if the connection failed before the request body was sent.
    # An HTTP response or a read timeout may already represent a billable request.
    started = time.monotonic()
    for attempt in (1, 2):
        try:
            await client.call_json_with_validation(
                [{"role": "user", "content": content}],
                lambda data: (data == expected, "返回值与测试目标不符"),
                use_cache=False,
                retry_validation=False,
            )
            error = ""
        except httpx.RequestError as exc:
            reason, retryable = network_problem(exc)
            if retryable and attempt == 1:
                emit("deepseek_api", f"{label}检测 · {reason}，即将重试 1/1", "WARN")
                await asyncio.sleep(0.4)
                continue
            error = f"{reason}（{type(exc).__name__}）"
        except APIStatusError as exc:
            reason = {
                401: "身份验证失败，请检查已保存的密钥",
                402: "请检查账户余额",
                403: "接口拒绝访问，请检查账户和模型权限",
                404: "请检查接口地址与模型名称",
                429: "请求受限，请稍后再试",
            }.get(exc.status_code, "服务端异常" if exc.status_code >= 500 else "接口请求失败")
            error = f"{reason}（HTTP {exc.status_code}）"
        except (ValidationExhaustedError, json.JSONDecodeError, KeyError, IndexError):
            error = "已收到响应，但内容不符合检测要求"
        except Exception as exc:
            error = f"检测异常（{type(exc).__name__}）"
        elapsed = round((time.monotonic() - started) * 1000)
        status = error or ("重试后成功" if attempt == 2 else "成功")
        emit("deepseek_api", f"{label}检测 · {status}", "WARN" if error else "INFO", elapsed)
        return dict(ok=not error, attempts=attempt, elapsed_ms=elapsed, error=error)


async def test_api(cfg):
    started = time.monotonic()
    result = dict(model=cfg.deepseek_model, text_ok=False, vision_ok=False, checks={})
    failures, recovered = [], []
    try:
        if not cfg.deepseek_api_key:
            raise ValueError("尚未配置 API Key")
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(buf, "JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        image = [
            {"type": "text", "text": '识别图片主色，用英文小写返回 JSON {"color":"..."}'},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        async with DeepSeekClient(
            replace(cfg, deepseek_max_retries=0, deepseek_timeout_sec=15)
        ) as client:
            for name, label, content, expected in (
                ("text_ok", "文本", '请仅返回 JSON {"ok":true}', {"ok": True}),
                ("vision_ok", "视觉", image, {"color": "red"}),
            ):
                check = await _probe_api(client, label, content, expected)
                result["checks"][name] = check
                result[name] = check["ok"]
                if not check["ok"]:
                    failures.append(f"{label}检测失败 · {check['error']}")
                elif check["attempts"] > 1:
                    recovered.append(f"{label}重试后成功")
    except Exception as exc:
        failures.append(f"无法执行检测 · {redact(exc)}")
    return dict(
        result,
        ok=not failures,
        rtt_ms=round((time.monotonic() - started) * 1000),
        detail=" / ".join(failures or recovered) or "连通成功",
    )
