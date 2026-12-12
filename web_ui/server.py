"""Local HTTP API. Static assets are public, all data routes share the token guard."""

import asyncio
import hmac
import io
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlsplit

from pipeline import logging_hub as log
from pipeline.output_access import OutputDirectoryError, output_status

from . import artifacts as art
from . import secrets_store, settings
from .job_manager import JobManager, scan

STATIC = Path(__file__).parent / "static"


def parse_range(header, size):
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match or not any(match.groups()) or size <= 0:
        raise ValueError("无效范围")
    first, last = match.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(size - 1, int(last)) if first and last else size - 1
    if not 0 <= start <= end:
        raise ValueError("超出文件范围")
    return start, end


def matches(row, query):
    for key in ("level", "stage", "video_id"):
        if query.get(key) and row.get(key) not in query[key].split(","):
            return False
    if query.get("q", "").casefold() not in str(row).casefold():
        return False
    if query.get("retry") and not re.search("429|重试|retry", row["msg"], re.IGNORECASE):
        return False
    return not query.get("slow") or row.get("elapsed_ms", 0) > 10000


def encode(data):
    return json.dumps(log.sanitized(data), ensure_ascii=False).encode()


def log_rows(query, root):
    if not query.get("dir"):
        yield from log.records()
        return
    folder = art.allowed(query["dir"], root)
    file = art.allowed(folder / "logs" / "pipeline.jsonl", root)
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                yield log.sanitized(json.loads(line))
            except json.JSONDecodeError:
                continue


def copy_bytes(src, dst, length):
    while length:
        block = src.read(min(length, 256 * 1024))
        if not block:
            raise ConnectionError("传输提前结束")
        dst.write(block)
        length -= len(block)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        # Request lines can contain the workbench token.
        pass

    def respond(self, code, mime, size=None, filename=None, **headers):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        if size is not None:
            self.send_header("Content-Length", str(size))
        if filename:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(filename))
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        self.sent = True

    def send_bytes(self, data, mime="application/json; charset=utf-8", code=200, filename=None):
        self.respond(code, mime, len(data), filename)
        if self.command != "HEAD":
            self.wfile.write(data)

    def handle_request(self):
        self.sent = False
        try:
            self.jobs = self.server.jobs
            u = urlsplit(self.path)
            self.query = dict(parse_qsl(u.query))
            self.route = u.path
            if u.path in ("/", "/static/index.html", "/static/app.js", "/static/style.css"):
                return self.file(STATIC / (Path(u.path).name or "index.html"))
            token = self.server.token
            supplied = self.headers.get("X-Workbench-Token") or self.query.get("token", "")
            if token and not hmac.compare_digest(token.encode(), supplied.encode()):
                return self.send_bytes(encode({"error": "访问令牌无效"}), code=401)
            host = self.headers.get("Host", "")
            if self.server.server_address[0] == "127.0.0.1" and urlsplit("//" + host).hostname not in (
                "localhost",
                "127.0.0.1",
            ):
                raise PermissionError("Host 无效")
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != host:
                raise PermissionError("拒绝跨站请求")
            if self.command == "POST":
                length = int(self.headers.get("Content-Length", "0"))
                if u.path == "/api/upload":
                    result = self.upload(length)
                else:
                    if not 0 <= length <= 4 * 1024 * 1024:
                        raise ValueError("请求体大小无效")
                    if length and self.headers.get_content_type() != "application/json":
                        raise ValueError("需要 JSON 请求")
                    body = json.loads(self.rfile.read(length) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("请求格式无效")
                    result = self.post(body)
            else:
                result = self.get()
            if not self.sent:
                self.send_bytes(encode(result))
        except ConnectionError:
            pass
        except OutputDirectoryError as exc:
            self.send_bytes(encode({"error": str(exc), "code": "output_unwritable"}), code=400)
        except Exception as exc:
            if self.sent:
                return
            code = (
                403
                if isinstance(exc, PermissionError)
                else 404
                if isinstance(exc, FileNotFoundError)
                else 400
            )
            self.send_bytes(encode({"error": str(exc) or "请求失败"}), code=code)

    do_GET = do_POST = do_HEAD = handle_request

    def file(self, path):
        with path.open("rb") as src:
            size = os.fstat(src.fileno()).st_size
            start, end, code = 0, size - 1, 200
            headers = {"Accept_Ranges": "bytes"}
            if self.headers.get("Range"):
                try:
                    start, end = parse_range(self.headers["Range"], size)
                except ValueError:
                    return self.respond(416, "text/plain", 0, Content_Range=f"bytes */{size}")
                code = 206
                headers["Content_Range"] = f"bytes {start}-{end}/{size}"
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            length = end - start + 1
            self.respond(code, mime, length, path.name if "download" in self.query else None, **headers)
            if self.command != "HEAD":
                src.seek(start)
                copy_bytes(src, self.wfile, length)

    def upload(self, length):
        suffix = Path(self.query.get("name", "")).suffix.lower()
        if (
            suffix not in art.VIDEOS
            or length <= 0
            or self.headers.get_content_type().startswith(("text/", "multipart/", "application/x-www"))
        ):
            raise ValueError("请直接上传 MP4 / MOV / MKV 文件")
        root = self.jobs.cfg.workspace_root
        folder = art.allowed(root / "samples" / "_uploads", root)
        folder.mkdir(parents=True, exist_ok=True)
        if length > shutil.disk_usage(folder).free:
            raise ValueError("磁盘空间不足")
        path = folder / (uuid.uuid4().hex + suffix)
        tmp = path.with_suffix(".part")
        try:
            with tmp.open("xb") as stream:
                copy_bytes(self.rfile, stream, length)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return dict(path=str(path))

    def post(self, body):
        jobs, path = self.jobs, self.route
        if path in ("/api/settings", "/api/history/apply-grid", "/api/settings/secrets"):
            with jobs.lock:
                if jobs.running and "paths.output_root" in body:
                    raise ValueError("请在任务结束后切换输出目录")
                if path.endswith("secrets"):
                    secrets_store.save(body.get("DEEPSEEK_API_KEY"), body.get("DEEPSEEK_BASE_URL"))
                else:
                    settings.update(jobs.config, body, path.endswith("apply-grid"))
                jobs.refresh()
                return settings.public(jobs.cfg)
        if path == "/api/settings/test-api":
            return asyncio.run(settings.test_api(jobs.cfg))
        if path == "/api/settings/test-output":
            directory = jobs.cfg.output_root
            if "output_root" in body and not os.getenv("RCO_OUTPUT_DIR"):
                directory = jobs.cfg.workspace_root / settings.validate(
                    "paths.output_root", body["output_root"]
                )
            return output_status(directory)
        if path == "/api/scan-dir":
            files = scan(body, jobs.cfg)
            return dict(files=files, count=len(files), size=sum(x["size"] for x in files))
        if path in (
            "/api/jobs/run-video",
            "/api/jobs/run-batch",
            "/api/jobs/eval-grid",
            "/api/jobs/rescan",
        ):
            return jobs.start(path.split("/")[-1], body)
        if path in ("/api/jobs/pause", "/api/jobs/stop"):
            return jobs.control(path.split("/")[-1])
        if path == "/api/review/action":
            return jobs.review(body)
        raise FileNotFoundError("接口不存在")

    def get(self):
        jobs, path, q = self.jobs, self.route, self.query
        cfg = jobs.cfg
        root = cfg.output_root
        if path == "/api/state":
            return jobs.state()
        if path == "/api/env-check":
            return jobs.check()
        if path == "/api/settings":
            return settings.public(cfg)
        if path == "/api/media":
            if q.get("review_dir"):
                file = art.review_source(art.allowed(q["review_dir"], root), q["path"])
            else:
                file = art.allowed(q["path"], root, cfg.workspace_root, jobs.input_dir)
            if file.suffix.lower() not in art.VIDEOS | {".jpg", ".jpeg", ".png"}:
                raise PermissionError("仅允许视频和图片")
            return self.file(file)
        if path == "/api/history/export":
            folder = art.allowed(q["dir"], root)
            files = art.export_files(folder)
            self.respond(200, "application/zip", filename=folder.name + "-成片.zip", Connection="close")
            self.close_connection = True
            if self.command != "HEAD":
                with zipfile.ZipFile(
                    self.wfile, "w", compression=zipfile.ZIP_STORED, allowZip64=True
                ) as archive:
                    for file, name in files:
                        archive.write(file, arcname=name)
            return
        if path in ("/api/review/list", "/api/history"):
            items = art.history(root)
            items["reviews"] = [x for x in items["reviews"] if Path(x["dir"]) not in jobs.approved]
            jobs.review_count = len(items["reviews"])
            return items if path.endswith("history") else items["reviews"]
        if path == "/api/review/detail":
            folder = art.allowed(q["dir"], root)
            if not folder.is_dir():
                raise FileNotFoundError("任务目录不存在")
            return art.detail(folder)
        if path in ("/api/stream", "/api/logs/stream"):
            return self.stream(path == "/api/logs/stream")
        if path == "/api/logs/history":
            page = max(1, int(q.get("page", 1)))
            limit = min(5000, max(1, int(q.get("limit", 500))))
            total, rows = 0, []
            for row in log_rows(q, root):
                if matches(row, q):
                    if (page - 1) * limit <= total < page * limit:
                        rows.append(row)
                    total += 1
            return dict(rows=rows, total=total, page=page)
        if path == "/api/logs/download":
            return self.download(root)
        raise FileNotFoundError("接口不存在")

    def stream(self, logs):
        cursor = int(self.headers.get("Last-Event-ID") or self.query.get("after", 0))
        self.respond(200, "text/event-stream; charset=utf-8", X_Accel_Buffering="no")
        if self.command == "HEAD":
            return
        while not self.jobs.closed.is_set():
            if logs:
                rows = log.records(cursor, 10)
                self.wfile.write(b": keepalive\n\n")
                for row in rows:
                    cursor = row["seq"]
                    if matches(row, self.query):
                        self.wfile.write(f"id: {cursor}\ndata: ".encode() + encode(row) + b"\n\n")
            else:
                self.wfile.write(b"data: " + encode(self.jobs.state()) + b"\n\n")
            self.wfile.flush()
            if not logs:
                time.sleep(0.5 if self.jobs.running else 1.5)

    def download(self, root):
        q = self.query
        fmt = q.get("format", "jsonl")
        if fmt == "zip":
            folder = art.allowed(q["dir"], root)
            if not (folder / "probe.json").is_file():
                raise ValueError("请选择单条视频")
            parent = next(
                (
                    d
                    for d in (folder, *folder.parents)
                    if d.is_relative_to(root.resolve()) and (d / "logs/pipeline.jsonl").exists()
                ),
                folder,
            )
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for file in folder.rglob("*.json"):
                    file = art.allowed(file, folder)
                    z.writestr(
                        file.relative_to(folder).as_posix(),
                        encode(json.loads(file.read_text(encoding="utf-8"))),
                    )
                rows = (
                    log_rows({"dir": str(parent)}, root)
                    if (parent / "logs/pipeline.jsonl").exists()
                    else log.records()
                )
                z.writestr(
                    "pipeline.jsonl",
                    b"".join(encode(r) + b"\n" for r in rows if r.get("directory") == str(folder)),
                )
            return self.send_bytes(archive.getvalue(), "application/zip", filename="diagnostics.zip")
        if fmt not in ("log", "jsonl"):
            raise ValueError("格式无效")
        rows = log_rows(q, root)
        if fmt == "log":
            content = "".join(
                f"{r['ts']} {r['level']} {r['video_id']} {r['stage']} {r['msg']} {r['elapsed_ms']}ms\n"
                for r in rows
                if matches(r, q)
            ).encode()
        else:
            content = b"".join(encode(r) + b"\n" for r in rows)
        self.send_bytes(content, "application/octet-stream", filename="pipeline." + fmt)


def create_server(host="127.0.0.1", port=8788, token="", config=None):
    server = ThreadingHTTPServer((host, port), Handler)
    server.token = token
    server.jobs = JobManager(config)
    return server


def serve(args):
    with create_server(args.host, args.port, args.token, args.config) as server:
        for target in (server.jobs.check, server.jobs.monitor):
            threading.Thread(target=target, daemon=True).start()
        host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
        url = f"http://{host}:{server.server_port}/"
        print("裁剪工作台", url, flush=True)
        if not args.no_browser:
            webbrowser.open(url + ("#token=" + quote(args.token, safe="") if args.token else ""))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.jobs.closed.set()
    return 0
