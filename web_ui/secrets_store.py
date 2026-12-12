"""Local secrets. Nonempty process environment takes precedence at startup."""

import os
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT = Path(__file__).resolve().parents[1] / ".secrets" / "api.env"
KEY, URL = "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"
_lock = threading.RLock()


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def mask(key):
    return (key[:5] + "****" + key[-4:] if len(key) >= 14 else "****") if key else ""


def validate_url(value):
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or any(c.isspace() for c in value)
    ):
        raise ValueError("请输入有效的 HTTP(S) 接口地址，不能包含凭据或查询参数")
    return value.rstrip("/")


def read(path):
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name in (KEY, URL) and value.strip():
                values[name] = value.strip()
    return values


def load(path=DEFAULT):
    with _lock:
        for name, value in read(path).items():
            if not os.environ.get(name, "").strip():
                os.environ[name] = value


def save(key, base_url=None, path=DEFAULT):
    if not isinstance(key, str) or not key.isascii() or not key.isprintable() or not key or " " in key:
        raise ValueError("密钥不能为空或包含空格、换行等特殊字符")
    with _lock:
        values = read(path)
        values[KEY] = key
        if base_url:
            values[URL] = validate_url(base_url)
        atomic_write(path, "".join(f"{k}={v}\n" for k, v in values.items()))
        os.environ[KEY] = key
        if base_url:
            os.environ[URL] = values[URL]
    return mask(key)
