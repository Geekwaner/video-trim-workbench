"""Context-local batch and video identifiers propagate to asyncio tasks and to_thread."""

import datetime
import json
import os
import re
import sys
import threading
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_sensitive = re.compile(r"(?i)Bearer\s+[a-z0-9._~+/=-]+|sk-[a-z0-9_-]{4,}")
_context = ContextVar("pipeline_log", default=None)
_changed = threading.Condition()
_records = deque(maxlen=5000)
_seq = 0


def redact(value):
    text = str(value)
    for key in (os.getenv("DEEPSEEK_API_KEY"), current().get("secret")):
        if key:
            text = text.replace(key, "****")
    return _sensitive.sub("****", text)


def sanitized(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {redact(k): sanitized(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitized(v) for v in value]
    return value


@contextmanager
def scope(**values):
    token = _context.set({**current(), **values})
    try:
        yield
    finally:
        _context.reset(token)


def current():
    return _context.get() or {}


def emit(stage, msg, level="INFO", elapsed_ms=0, **fields):
    global _seq
    ctx = current()
    root = ctx.get("root")
    with _changed:
        _seq += 1
        row = dict(
            seq=_seq,
            ts=datetime.datetime.now().isoformat(timespec="milliseconds"),
            level=level,
            batch_id=Path(root).name if root else "",
            video_id=ctx.get("video_id", ""),
            directory=str(ctx.get("directory", "")),
            stage=stage,
            msg=str(msg),
            elapsed_ms=elapsed_ms,
            **fields,
        )
        row = sanitized(row)
        if root:
            path = Path(root) / "logs" / "pipeline.jsonl"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as exc:
                # A disk failure must not mask the original error or break live reporting.
                row["msg"] += " · 日志写入失败：" + redact(exc)
                if row["level"] != "ERROR":
                    row["level"] = "WARN"
        _records.append(row)
        try:
            print(json.dumps(row, ensure_ascii=False), file=sys.stdout, flush=True)
        except UnicodeEncodeError:
            print(json.dumps(row), file=sys.stdout)
        _changed.notify_all()
    if ctx.get("notify"):
        ctx["notify"](row)
    return row


def records(after=0, wait=0):
    # Each SSE reader owns a cursor. Slow clients cannot block producers.
    with _changed:
        if wait:
            _changed.wait_for(lambda: _seq > after, wait)
        return [row for row in _records if row["seq"] > after]
