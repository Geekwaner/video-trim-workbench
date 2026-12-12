"""Offline workbench regression tests. No FFmpeg, GPU, model or web framework required."""

import asyncio
import errno
import http.client
import importlib.util
import io
import json
import os
import socket
import ssl
import tempfile
import threading
import time
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode

from pipeline import logging_hub as log
from pipeline.config import PipelineConfig, load_config
from pipeline.models import ScanCoverage
from pipeline.output_access import (
    OutputDirectoryError,
    output_status,
    require_writable_output,
)
from pipeline.plan_engine import build_cut_plan
from web_ui import artifacts, secrets_store, settings
from web_ui.job_manager import JobManager, scan
from web_ui.server import create_server, parse_range


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = patch.dict(
            os.environ, DEEPSEEK_API_KEY="sk-example123456789", RCO_OUTPUT_DIR=str(self.root)
        )
        env.start()
        self.addCleanup(env.stop)
        self.cfg = PipelineConfig(output_root=self.root)

    def test_secrets(self):
        path = self.root / ".secrets/api.env"
        key = "sk-abcde-123456789"
        masked = secrets_store.save(key, "https://host.test/", path)
        self.assertEqual(masked, "sk-ab****6789")
        self.assertEqual(os.environ[secrets_store.KEY], key)
        os.environ[secrets_store.KEY] = "external"
        secrets_store.load(path)
        self.assertEqual(os.environ[secrets_store.KEY], "external")
        os.environ[secrets_store.KEY] = ""
        secrets_store.load(path)
        self.assertEqual(os.environ[secrets_store.KEY], key)
        self.assertEqual(load_config().deepseek_base_url, "https://host.test")
        with self.assertRaises(ValueError):
            secrets_store.save("x\nDEEPSEEK_BASE_URL=http://other", path=path)
        self.assertEqual(secrets_store.read(path)[secrets_store.KEY], key)

    def test_redaction_and_log_file(self):
        console = io.StringIO()
        with redirect_stdout(console), log.scope(root=self.root, video_id="a.mp4"):
            row = log.emit("asr", "Bearer secret12345 sk-abcdef12345 " + self.cfg.deepseek_api_key)
        saved = (self.root / "logs/pipeline.jsonl").read_text(encoding="utf-8")
        for secret in ("secret12345", "sk-abcdef12345", self.cfg.deepseek_api_key):
            self.assertNotIn(secret, console.getvalue() + saved)
        self.assertEqual(json.loads(saved), row)
        self.assertEqual(log.records(row["seq"] - 1)[0]["video_id"], "a.mp4")

    def test_output_probe_creates_missing_directory_and_cleans_up(self):
        directory = self.root / "导出" / "新目录"
        self.assertTrue(output_status(directory)["ok"])
        self.assertEqual(list(directory.iterdir()), [])
        existing = directory / "original.mp4"
        existing.write_bytes(b"unchanged")
        require_writable_output(directory)
        self.assertEqual(list(directory.iterdir()), [existing])
        self.assertFalse(output_status(existing)["ok"])
        self.assertEqual(existing.read_bytes(), b"unchanged")

    def test_output_probe_retries_delayed_windows_delete(self):
        original = Path.rmdir
        attempts = []

        def delayed(path):
            attempts.append(path)
            if len(attempts) == 1:
                raise OSError(errno.ENOTEMPTY, "pending deletion")
            original(path)

        with patch.object(Path, "rmdir", delayed):
            require_writable_output(self.root)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_file_write_denied_after_directory_creation(self):
        with patch("pipeline.output_access.tempfile.NamedTemporaryFile", side_effect=PermissionError):
            status = output_status(self.root)
        self.assertFalse(status["ok"])
        self.assertIn("写入权限", status["hint"])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_unwritable_output_never_launches_or_counts_failures(self):
        jobs = JobManager()
        video = self.root / "source.mp4"
        video.touch()
        params = {"video": str(video), "input_dir": str(self.root)}
        with (
            patch("pipeline.output_access.tempfile.mkdtemp", side_effect=PermissionError),
            patch.object(jobs, "_launch") as launch,
            redirect_stdout(io.StringIO()),
        ):
            for action in ("run-video", "run-batch", "eval-grid"):
                with self.subTest(action=action), self.assertRaises(OutputDirectoryError):
                    jobs.start(action, params)
            launch.assert_not_called()
        state = jobs.state()
        self.assertFalse(state["running"])
        self.assertEqual((state["total"], state["done"], state["tokens"]), (0, 0, 0))
        self.assertIn("任务未启动", log.records()[-1]["msg"])

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "editing settings requires PyYAML")
    def test_invalid_output_does_not_overwrite_configuration(self):
        config = self.root / "config.yaml"
        original = "paths:\n  output_root: runs\n"
        config.write_text(original, encoding="utf-8")
        with (
            patch.dict(os.environ, RCO_OUTPUT_DIR=""),
            patch("web_ui.settings.WORKSPACE_ROOT", self.root),
        ):
            with self.assertRaises(OutputDirectoryError):
                settings.update(config, {"paths.output_root": config.name})
            self.assertEqual(config.read_text(encoding="utf-8"), original)
            settings.update(config, {"paths.output_root": "relative"})
            self.assertTrue((self.root / "relative").is_dir())

    def test_disk_log_failure_preserves_live_error(self):
        blocked = self.root / "logs"
        blocked.write_text("existing", encoding="utf-8")
        received = []
        with log.scope(root=self.root, notify=received.append), redirect_stdout(io.StringIO()):
            event = log.emit("runner", "原始异常", "ERROR")
        self.assertIn("原始异常", event["msg"])
        self.assertIn("日志写入失败", event["msg"])
        self.assertEqual(received, [event])
        self.assertEqual(log.records(event["seq"] - 1)[0], event)
        self.assertEqual(blocked.read_text(encoding="utf-8"), "existing")

    def test_range(self):
        for spec, pair in (("0-0", (0, 0)), ("2-", (2, 9)), ("-3", (7, 9)), ("0-99", (0, 9))):
            self.assertEqual(parse_range("bytes=" + spec, 10), pair)
        for spec in ("-", "-0", "10-", "4-2", "0-1,4-6"):
            with self.assertRaises(ValueError):
                parse_range("bytes=" + spec, 10)

    def test_path_boundary(self):
        for path in (
            self.root / ".." / "video.mp4",
            self.root / ".secrets/api.env",
            Path(str(self.root) + "evil"),
        ):
            with self.assertRaises(PermissionError):
                artifacts.allowed(path, self.root)

    def test_review_edits(self):
        probe = dict(source_duration_ms=10000)
        plan, _ = build_cut_plan(
            probe, [], [], ScanCoverage("complete"), self.cfg, extra_delete_intervals=[(0, 8000, "hit")]
        )
        changes = [dict(start_ms=100, end_ms=6000), dict(start_ms=6200, end_ms=8000, decision="keep")]
        draft, _ = artifacts.edit_plan(plan, probe, changes, self.cfg, False)
        self.assertEqual(draft["qa_status"], "needs_review")
        self.assertFalse(draft["validation_summary"]["can_render"])
        approved, _ = artifacts.edit_plan(draft, probe, changes, self.cfg, True)
        self.assertTrue(approved["validation_summary"]["can_render"])
        self.assertTrue(approved["user_confirmed"])
        self.assertEqual(approved["removed_fraction"], 0.59)
        self.assertEqual(approved["keep_intervals"][-1]["start_ms"], 6000)
        with self.assertRaises(ValueError):
            artifacts.edit_plan(plan, probe, [dict(start_ms=42, end_ms=4)], self.cfg, True)
        plan["scan_coverage"]["visual"] = "incomplete"
        with self.assertRaises(ValueError):
            artifacts.edit_plan(plan, probe, changes, self.cfg, True)

    def test_scan_skip_verified_only(self):
        source = self.root / "Test.MP4"
        source.touch()
        (self.root / "Test.mkv").touch()
        folder = self.root / "review"
        folder.mkdir()
        (folder / "cleaned.mp4").write_bytes(b"video")
        artifacts.write(folder, "verify.json", dict(ok=True, qa_status="passed"))
        params = dict(input_dir=str(self.root), keyword="test", skip_existing=True)
        for status, count in [("needs_review", 2), ("passed", 1)]:
            artifacts.write(folder, "result.json", dict(video=str(source), qa_status=status))
            self.assertEqual(len(scan(params, self.cfg)), count)

    def test_pause_and_stop_dispatch(self):
        jobs = JobManager()
        jobs.running = True
        jobs.started = time.monotonic()

        async def check():
            jobs.control("pause")
            waiting = asyncio.create_task(jobs.dispatch())
            await asyncio.sleep(0)
            self.assertFalse(waiting.done())
            jobs.control("pause")
            self.assertTrue(await waiting)
            jobs.control("stop")
            self.assertFalse(await jobs.dispatch())

        asyncio.run(check())

    def test_settings_whitelist(self):
        with self.assertRaises(ValueError):
            settings.validate("vision.coarse_fps", 2)
        with self.assertRaises(ValueError):
            settings.validate("deepseek.api_key", "secret")
        with self.assertRaises(ValueError):
            settings.validate("deepseek.max_concurrency", True)
        with self.assertRaises(ValueError):
            settings.validate("deepseek.model", self.cfg.deepseek_api_key)

    def http(self):
        server = create_server(port=0, token="ticket")
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.jobs.closed.set)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()

        def request(path, headers=None, auth=True, body=None):
            client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            self.addCleanup(client.close)
            client.request(
                "GET" if body is None else "POST",
                path,
                body=None if body is None else json.dumps(body),
                headers={
                    "Content-Type": "application/json",
                    **({"X-Workbench-Token": "ticket"} if auth else {}),
                    **(headers or {}),
                },
            )
            response = client.getresponse()
            self.addCleanup(response.close)
            return response

        return request

    def mock_probes(self, replies):
        from httpx import AsyncClient, Response

        def answer(data):
            if isinstance(data, dict):
                return Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})
            return data

        with (
            patch.dict(os.environ, DEEPSEEK_BASE_URL="http://127.0.0.1:1"),
            patch.object(AsyncClient, "post", side_effect=[answer(r) for r in replies]) as post,
            patch("web_ui.settings.asyncio.sleep"),
            redirect_stdout(io.StringIO()) as stream,
        ):
            response = self.http()("/api/settings/test-api", body={})
            self.assertEqual(response.status, 200)
            result = json.loads(response.read())
        self.assertNotIn(self.cfg.deepseek_api_key, stream.getvalue() + json.dumps(result))
        self.assertNotIn("重试 0/0", stream.getvalue())
        self.assertEqual(post.await_count, len(replies))
        return result, [call.kwargs["json"]["messages"][0]["content"] for call in post.await_args_list]

    def test_text_connect_error_retries_only_text(self):
        import httpx

        result, inputs = self.mock_probes([httpx.ConnectError(""), {"ok": True}, {"color": "red"}])
        self.assertTrue(result["ok"])
        self.assertIn("文本重试后成功", result["detail"])
        self.assertEqual(result["checks"]["text_ok"]["attempts"], 2)
        self.assertEqual(result["checks"]["vision_ok"]["attempts"], 1)
        self.assertIsInstance(inputs[0], str)
        self.assertEqual(inputs[0], inputs[1])
        self.assertIsInstance(inputs[2], list)

    def test_probe_network_failure_maintains_partial_result(self):
        import httpx

        result, _ = self.mock_probes(
            [httpx.ConnectTimeout(""), httpx.ConnectError(""), {"color": "red"}]
        )
        self.assertFalse(result["ok"])
        self.assertFalse(result["text_ok"])
        self.assertTrue(result["vision_ok"])
        self.assertIn("未能建立连接", result["detail"])
        self.assertEqual(result["checks"]["text_ok"]["attempts"], 2)

    def test_probe_does_not_resend_after_response_or_read_timeout(self):
        import httpx

        for failure, hint in (
            (httpx.ReadTimeout(""), "等待响应超时"),
            (httpx.Response(401, text=self.cfg.deepseek_api_key), "身份验证失败"),
            (httpx.Response(429), "请求受限"),
            (httpx.Response(522), "服务端异常"),
            ({"color": "blue"}, "不符合检测要求"),
        ):
            with self.subTest(hint=hint):
                result, _ = self.mock_probes([{"ok": True}, failure])
                self.assertTrue(result["text_ok"])
                self.assertFalse(result["vision_ok"])
                self.assertIn(hint, result["detail"])
                self.assertEqual(result["checks"]["vision_ok"]["attempts"], 1)

    def test_probe_classifies_nested_connection_errors(self):
        import httpx

        for cause, hint in ((ssl.SSLCertVerificationError(), "证书"), (socket.gaierror(), "DNS")):
            exc = httpx.ConnectError("")
            exc.__cause__ = cause
            result, _ = self.mock_probes([exc, {"color": "red"}])
            self.assertIn(hint, result["detail"])
            self.assertEqual(result["checks"]["text_ok"]["attempts"], 1)

    def test_http_permission_failure_is_reported_before_job_acceptance(self):
        request = self.http()
        (self.root / "clip.mp4").touch()
        status = json.loads(request("/api/settings/test-output", body={}).read())
        self.assertTrue(status["ok"])
        with patch("pipeline.output_access.tempfile.mkdtemp", side_effect=PermissionError):
            status = json.loads(request("/api/settings/test-output", body={}).read())
            self.assertFalse(status["ok"])
            response = request("/api/jobs/run-batch", body={"input_dir": str(self.root)})
        self.assertEqual(response.status, 400)
        result = json.loads(response.read())
        self.assertEqual(result["code"], "output_unwritable")
        self.assertIn(str(self.root), result["error"])
        self.assertFalse(json.loads(request("/api/state").read())["running"])

    def test_http_media_and_settings(self):
        request = self.http()
        self.assertEqual(request("/api/state", auth=False).status, 401)
        body = request("/api/settings?token=ticket", auth=False).read().decode()
        self.assertNotIn(self.cfg.deepseek_api_key, body)
        self.assertNotIn("coarse_fps", body)
        self.assertIn("****", body)
        video = self.root / "原片.mp4"
        video.write_bytes(b"0123456789")
        path = "/api/media?" + urlencode(dict(path=video))
        response = request(path, {"Range": "bytes=2-5"})
        self.assertEqual(response.status, 206)
        self.assertEqual(response.getheader("Content-Range"), "bytes 2-5/10")
        self.assertEqual(response.read(), b"2345")
        self.assertEqual(request(path, {"Range": "bytes=10-"}).status, 416)
        for url in ("review/detail?", "logs/download?format=zip&", "logs/history?"):
            self.assertEqual(request("/api/" + url + urlencode(dict(dir=self.root.parent))).status, 403)
        self.assertEqual(request("/api/media?path=.secrets/api.env").status, 403)

    def test_batch_export_filters_candidates_and_uses_latest_verdict(self):
        request = self.http()
        folder = self.root / "batch"
        items = []
        for i, status in enumerate(["passed", "needs_review", "passed", "passed", "passed", "rejected"]):
            run = folder / str(i)
            run.mkdir(parents=True)
            items.append(dict(output_dir=str(run), qa_status="needs_review"))
            artifacts.write(run, "result.json", dict(qa_status=status, video="样片.mp4"))
            if i != 2:
                artifacts.write(run, "verify.json", dict(ok=True, qa_status="passed"))
            (run / "cleaned.mp4").write_bytes(str(i).encode() if i != 3 else b"")
            (run / "cleaned_p2.mp4").write_bytes(b"candidate")
        artifacts.write(folder, "batch_summary.json", dict(results=items))
        batch = artifacts.history(self.root)["batches"][0]
        self.assertEqual(batch["passed"], 2)
        url = "/api/history/export?" + urlencode(dict(dir=folder))
        self.assertEqual(request(url, auth=False).status, 401)
        self.assertEqual(
            request("/api/history/export?" + urlencode(dict(dir=self.root.parent))).status, 403
        )
        response = request(url)
        self.assertEqual(response.status, 200)
        with zipfile.ZipFile(io.BytesIO(response.read())) as z:
            self.assertEqual(z.namelist(), ["001-样片.mp4", "002-样片.mp4"])
            self.assertEqual([z.read(n) for n in z.namelist()], [b"0", b"4"])
        for i in ("0", "4"):
            artifacts.write(folder / i, "verify.json", dict(ok=False, qa_status="needs_review"))
        self.assertEqual(request(url).status, 400)

    def test_rescan_targets_incomplete_only_with_explicit_confirmation(self):
        request = self.http()
        folder = self.root / "batch"
        items = []
        for i, status in enumerate(["needs_review", "needs_review", "blocked", "rejected"]):
            run = folder / str(i)
            run.mkdir(parents=True)
            video = self.root / f"{i}.mp4"
            video.touch()
            items.append(dict(output_dir=str(run), qa_status=status, video=str(video)))
            artifacts.write(run, "probe.json", dict(input=str(video)))
            artifacts.write(run, "result.json", items[-1])
            if status == "blocked":
                artifacts.write(run, "transcript.json", dict(status="incomplete"))
            else:
                coverage = ScanCoverage("complete", {"a:0": "complete" if i == 1 else "incomplete"})
                artifacts.write(
                    run, "cut-plan.json", dict(qa_status=status, scan_coverage=coverage.to_dict())
                )
        artifacts.write(folder, "batch_summary.json", dict(results=items))
        sources = [self.root / "0.mp4", self.root / "2.mp4"]
        self.assertEqual(artifacts.rescan_sources(folder, self.root), sources)
        self.assertEqual(artifacts.rescan_sources(folder / "0", self.root), sources[:1])
        data = dict(dir=str(folder), confirm_high_removal=True, mode="preview")
        with patch.object(JobManager, "_launch") as launch:
            self.assertEqual(request("/api/jobs/rescan", body=data).status, 400)
            launch.assert_not_called()
            data["confirm_api_cost"] = True
            self.assertEqual(request("/api/jobs/rescan", body=data).status, 200)
            root, total, _, execute = launch.call_args.args
            self.assertNotEqual(root, folder)
            self.assertEqual(total, 2)
            with patch("web_ui.job_manager.run_batch") as batch:
                asyncio.run(execute())
                self.assertEqual(batch.await_args.args[0], sources)
                self.assertEqual(batch.await_args.kwargs["mode"], "auto")
                self.assertFalse(batch.await_args.kwargs["user_confirmed"])
        artifacts.write(folder / "0", "probe.json", dict(input=str(self.root / "1.mp4")))
        with self.assertRaises(ValueError):
            artifacts.rescan_sources(folder, self.root)

    def test_rescan_history_replaces_only_completed_sources(self):
        old, new = self.root / "old", self.root / "new"
        for batch in (old, new):
            items = []
            for i in ("a", "b"):
                run = batch / i
                run.mkdir(parents=True)
                video = self.root / f"{i}.mp4"
                video.touch()
                artifacts.write(run, "probe.json", dict(input=str(video)))
                status = "failed" if batch == new and i == "b" else "needs_review"
                items.append(dict(output_dir=str(run), video=str(video), qa_status=status))
                coverage = ScanCoverage("incomplete" if batch == old else "complete")
                artifacts.write(
                    run, "cut-plan.json", dict(qa_status=status, scan_coverage=coverage.to_dict())
                )
            summary = dict(results=items)
            if batch == new:
                summary["rescan_of"] = str(old)
            artifacts.write(batch, "batch_summary.json", summary)
        h = artifacts.history(self.root)
        self.assertEqual({Path(r["dir"]) for r in h["reviews"]}, {new / "a", old / "b"})
        self.assertEqual(artifacts.rescan_sources(old, self.root), [self.root / "b.mp4"])
        with self.assertRaises(ValueError):
            artifacts.rescan_sources(old / "a", self.root)

    def test_review_source_is_exact(self):
        folder = self.root / "legacy"
        folder.mkdir()
        source = self.root / "video.mp4"
        artifacts.write(folder, "probe.json", {"input": str(source)})
        artifacts.write(folder, "cut-plan.json", {"qa_status": "needs_review"})
        self.assertEqual(artifacts.review_source(folder, source), source)
        with self.assertRaises(PermissionError):
            artifacts.review_source(folder, source.with_name("other.mp4"))

    def test_save_and_reject_review(self):
        jobs = JobManager()
        folder = self.root / "batch" / "one"
        folder.mkdir(parents=True)
        probe = {"input": str(self.root / "demo.mp4"), "source_duration_ms": 9000}
        plan, _ = build_cut_plan(
            probe, [], [], ScanCoverage("complete"), self.cfg, extra_delete_intervals=[(0, 6000, "hit")]
        )
        artifacts.write(folder, "probe.json", probe)
        artifacts.write(folder, "cut-plan.json", plan)
        jobs.review(
            {
                "dir": str(folder),
                "action": "save_only",
                "intervals": [{"start_ms": 100, "end_ms": 900, "decision": "cut"}],
            }
        )
        saved = artifacts.read(folder, "cut-plan.json")
        self.assertEqual(saved["keep_intervals"][1]["start_ms"], 900)
        self.assertEqual(len(artifacts.history(self.root)["reviews"]), 1)
        jobs.review({"dir": str(folder), "action": "reject"})
        self.assertFalse(artifacts.history(self.root)["reviews"])

    def test_upload_and_scan(self):
        server = create_server(port=0)
        server.jobs.cfg.workspace_root = self.root
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()

        def post(url, data, content_type):
            client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                client.request("POST", url, data, {"Content-Type": content_type})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                return json.loads(response.read())
            finally:
                client.close()

        uploaded = post("/api/upload?name=../sample.mp4", b"example", "application/octet-stream")
        path = Path(uploaded["path"])
        self.assertEqual(path.parent, self.root / "samples" / "_uploads")
        self.assertEqual(path.read_bytes(), b"example")
        listing = post("/api/scan-dir", json.dumps({"input_dir": str(path.parent)}), "application/json")
        self.assertEqual(listing["size"], 7)

    def test_sse_history_and_zip(self):
        request = self.http()
        state = request("/api/stream")
        self.assertIn(b'"running"', state.readline())
        response = request("/api/logs/stream?level=WARN&stage=probe&video_id=clip.mp4")
        with log.scope(root=self.root, directory=self.root, video_id="clip.mp4"):
            log.emit("asr", "info")
            row = log.emit("probe", "429 重试", "WARN")
        for _ in range(12):
            line = response.readline()
            if line.startswith(b"data: "):
                self.assertEqual(json.loads(line[6:]), row)
                break
        else:
            self.fail("SSE did not return the matching event")
        query = urlencode(dict(dir=self.root, q="429"))
        found = json.loads(request("/api/logs/history?" + query).read())
        self.assertEqual(found["rows"], [row])
        artifacts.write(self.root, "probe.json", dict(input="clip.mp4"))
        (self.root / "clip.mp4").touch()
        data = request("/api/logs/download?format=zip&" + query).read()
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            self.assertEqual(set(archive.namelist()), {"probe.json", "pipeline.jsonl"})
            self.assertIn(b"429", archive.read("pipeline.jsonl"))


if __name__ == "__main__":
    unittest.main()
