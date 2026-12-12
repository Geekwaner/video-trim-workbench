"""One controlled pipeline batch at a time, with a FIFO for approved renders."""

import asyncio
import datetime
import shutil
import threading
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

from eval.benchmark_grid import run_grid_benchmark
from pipeline import logging_hub as log
from pipeline.asr_service import create_asr_service
from pipeline.config import DEFAULT_PIPELINE_YAML, load_config
from pipeline.llm_client import DeepSeekClient
from pipeline.models import ScanCoverage
from pipeline.output_access import OutputDirectoryError, require_writable_output
from pipeline.prompt_builder import PromptBuilder
from pipeline.render_verify import render_and_verify_loop
from pipeline.runner import run_batch, run_single_video

from . import artifacts as art
from . import settings
from .secrets_store import atomic_write


def scan(data, cfg):
    directory = Path(data["input_dir"]).resolve()
    if not data["input_dir"] or not directory.is_dir():
        raise ValueError("请输入有效的视频目录")
    skip = set()
    if data.get("skip_existing"):
        skip = {
            Path(r["video"]).resolve()
            for b in art.history(cfg.output_root)["batches"]
            for r in b["runs"]
            if r["cleaned"] and r["video"]
        }
    query = data.get("keyword", "").casefold()
    files = [
        p
        for p in sorted(directory.iterdir())
        if p.is_file()
        and p.suffix.lower() in art.VIDEOS
        and query in p.name.casefold()
        and p not in skip
        and not p.is_symlink()
        and not (data.get("skip_existing") and p.name.lower() == "cleaned.mp4")
    ]
    return [dict(path=str(p), name=p.name, size=p.stat().st_size) for p in files]


class JobManager:
    def __init__(self, config=None):
        self.config = Path(config or DEFAULT_PIPELINE_YAML)
        self.cfg = load_config(self.config)
        self.lock = threading.RLock()
        self.input_dir = None
        self.running = self.paused = self.stopping = False
        self.queue = deque()
        self.approved = set()
        self.active = {}
        self.counts = Counter()
        self.total = self.tokens = self.elapsed = 0
        self.batch_id = self.error = ""
        self.hardware, self.env = {}, {}
        self.review_count = 0
        self.dirty = threading.Event()
        self.dirty.set()
        self.closed = threading.Event()

    def refresh(self):
        self.cfg = load_config(self.config)
        self.dirty.set()

    def monitor(self):
        try:
            from bench.monitor import create_gpu_sampler, psutil

            gpu = create_gpu_sampler()
            if gpu:
                gpu.start()
        except ImportError:
            gpu = psutil = None
        try:
            while not self.closed.is_set():
                try:
                    cfg = self.cfg
                    if self.dirty.is_set():
                        self.dirty.clear()
                        reviews = art.history(cfg.output_root)["reviews"]
                        self.review_count = sum(Path(r["dir"]) not in self.approved for r in reviews)
                    disk = next(p for p in (cfg.output_root, *cfg.output_root.parents) if p.exists())
                    hw = dict(free_gb=round(shutil.disk_usage(disk).free / 2**30, 1))
                    if psutil:
                        hw.update(cpu=psutil.cpu_percent(), memory=psutil.virtual_memory().percent)
                    if gpu:
                        hw.update(gpu.read())
                    self.hardware = hw
                except Exception as exc:
                    log.emit("monitor", str(exc), "WARN")
                self.closed.wait(0.5 if self.running else 1.5)
        finally:
            if gpu:
                gpu.stop()

    def check(self):
        self.env = settings.environment(self.cfg)
        return self.env

    def state(self):
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.started if self.running else self.elapsed
            done = sum(self.counts.values())
            return dict(
                running=self.running,
                paused=self.paused,
                stopping=self.stopping,
                batch_id=self.batch_id,
                error=self.error,
                total=self.total,
                counts=dict(self.counts),
                tokens=self.tokens,
                done=done,
                elapsed_s=round(elapsed, 1),
                queued=len(self.queue),
                eta_s=round(elapsed * (self.total - done) / done) if done and self.running else None,
                throughput=round(60 * done / elapsed, 2) if elapsed else 0,
                active=[dict(x, elapsed_s=round(now - x["started"], 1)) for x in self.active.values()],
                hardware=self.hardware,
                review_count=self.review_count,
                asr=self.env.get("ASR", {}),
                lights={
                    **{k: v["ok"] for k, v in self.env.items()},
                    "API Key": bool(self.cfg.deepseek_api_key),
                },
            )

    def notify(self, row):
        with self.lock:
            key = row["directory"]
            self.tokens += row.get("tokens", 0)
            if row.get("event") == "start":
                self.active[key] = dict(
                    video_id=row["video_id"], started=time.monotonic(), directory=key
                )
            if row.get("event") == "finish":
                self.active.pop(key, None)
                status = row["status"]
                self.counts["failed" if status == "blocked" else status] += 1
                if status == "needs_review":
                    self.dirty.set()
            elif key in self.active and row["stage"] != "deepseek_api":
                self.active[key]["stage"] = row["stage"]
                if "removed_fraction" in row:
                    self.active[key]["fraction"] = row["removed_fraction"]

    async def dispatch(self):
        while self.paused and not self.stopping:
            await asyncio.sleep(0.15)
        return not self.stopping

    def control(self, action):
        with self.lock:
            if not self.running or self.stopping:
                raise ValueError("当前没有可操作的任务")
            if action == "pause":
                self.paused = not self.paused
            else:
                self.stopping, self.paused = True, False
                for _, _, folder, _ in self.queue:
                    self.approved.discard(folder)
                self.queue.clear()
            return self.state()

    def start(self, action, data):
        cfg = load_config(self.config)
        rescan_of = None
        if action == "rescan":
            if data.get("confirm_api_cost") is not True:
                raise ValueError("补扫可能产生 API 费用，请先确认")
            rescan_of = art.allowed(data["dir"], cfg.output_root)
            files = art.rescan_sources(rescan_of, cfg.output_root)
            # Always create a new batch with normal QA gates, ignoring any client overrides.
            action, data = "run-batch", {}
        elif action == "run-video":
            p = Path(data["video"]).resolve()
            if not p.is_file() or p.suffix.lower() not in art.VIDEOS:
                raise ValueError("请选择 MP4、MOV 或 MKV 视频")
            files = [p]
        else:
            files = [Path(x["path"]) for x in scan(data, cfg)]
            if not files:
                raise ValueError("没有匹配的视频")
        grids = data.get("grids", list(settings.GRIDS))
        limit = data.get("concurrency", 4)
        cfg.hwaccel = data.get("hwaccel", cfg.hwaccel)
        opts = dict(
            grid_override=data.get("grid") or None,
            mode=data.get("mode", "auto"),
            fit_1080p=data.get("fit_1080p", cfg.fit_1080p),
            user_confirmed=data.get("confirm_high_removal", False),
        )
        if (
            type(limit) != int
            or not 1 <= limit <= 8
            or cfg.hwaccel not in ("auto", "cpu", "discrete")
            or opts["mode"] not in ("auto", "preview")
            or opts["grid_override"] not in (*settings.GRIDS, None)
            or type(opts["user_confirmed"]) != bool
            or type(opts["fit_1080p"]) != bool
        ):
            raise ValueError("请检查运行参数与并发范围")
        total = len(files)
        if action == "eval-grid":
            if not isinstance(grids, list) or not grids or any(g not in settings.GRIDS for g in grids):
                raise ValueError("请至少选择一个有效网格")
            if data.get("gt_dir") and not Path(data["gt_dir"]).is_dir():
                raise ValueError("真值目录不存在")
            total *= len(grids)
        prefix = {"run-video": "video", "run-batch": "batch", "eval-grid": "eval-grid"}[action]
        root = cfg.output_root / (prefix + datetime.datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))

        async def execute():
            if action == "run-batch":
                await run_batch(
                    files,
                    root,
                    cfg,
                    concurrency=limit,
                    dispatch=self.dispatch,
                    rescan_of=rescan_of,
                    **opts,
                )
            elif action == "eval-grid":
                gt = Path(data.get("gt_dir") or cfg.workspace_root / "eval" / "ground_truth")
                await run_grid_benchmark(
                    files, grids, cfg, gt_dir=gt, out_dir=root, dispatch=self.dispatch
                )
            else:
                async with DeepSeekClient(cfg) as client:
                    await run_single_video(files[0], root, cfg, client, create_asr_service(cfg), **opts)

        with self.lock:
            if self.running:
                raise ValueError("已有任务运行中")
            try:
                require_writable_output(cfg.output_root)
            except OutputDirectoryError as exc:
                # No batch exists yet. Report only to the console and live log.
                log.emit("runner", f"任务未启动。{exc}", "ERROR")
                raise
            if not cfg.deepseek_api_key:
                raise ValueError("请在 API 与配置页保存 DeepSeek 密钥后再运行")
            if not cfg.workflow_rules:
                raise ValueError("未加载裁剪规则，请检查 paths.workflow_ssot 指向的 workflow.json")
            self.input_dir = files[0].parent
            self._launch(root, total, None, execute)
            return self.state()

    def _launch(self, root, total, review, execute):
        self.started = time.monotonic()
        self.running, self.paused, self.stopping = True, False, False
        self.active.clear()
        self.counts.clear()
        self.total, self.tokens, self.error, self.batch_id = total, 0, "", root.name

        def worker():
            with log.scope(root=root, notify=self.notify):
                try:
                    log.emit("runner", f"开始任务 · 共 {total} 条")
                    asyncio.run(execute())
                    log.emit("runner", "已停止派发" if self.stopping else "任务结束")
                except Exception as exc:
                    self.error = log.redact(exc)
                    with self.lock:
                        remaining = self.total - sum(self.counts.values())
                        self.counts["failed"] += min(remaining, max(1, len(self.active)))
                    log.emit("runner", self.error, "ERROR")
                finally:
                    with self.lock:
                        self.elapsed = time.monotonic() - self.started
                        self.active.clear()
                        self.running = self.paused = self.stopping = False
                        self.approved.discard(review)
                        self.dirty.set()
                        if self.queue:
                            self._launch(*self.queue.popleft())

        threading.Thread(target=worker, name="pipeline-job").start()

    def review(self, data):
        with self.lock:
            cfg = self.cfg
            folder = art.allowed(data["dir"], cfg.output_root)
            info = art.run_info(folder)
            if folder in self.approved or str(folder) in self.active or info["status"] != "needs_review":
                raise ValueError("该任务正在处理或已不在待审列表")
            action = data["action"]
            plan = art.read(folder, "cut-plan.json")
            require_writable_output(folder)
            if action == "reject":
                plan["qa_status"] = "rejected"
                art.write(folder, "cut-plan.json", plan)
            elif action in ("confirm_render", "save_only"):
                confirm = action == "confirm_render"
                probe = art.read(folder, "probe.json")
                edits = data.get(
                    "intervals",
                    plan.get(
                        "manual_edits",
                        plan["delete_intervals"]
                        + [dict(x, decision="review") for x in plan["review_intervals"]],
                    ),
                )
                plan, summary = art.edit_plan(plan, probe, edits, cfg, confirm)
                if confirm:
                    if not cfg.deepseek_api_key or not cfg.workflow_rules:
                        raise ValueError("渲染复检前请配置 API Key 和 workflow.json")
                    source = art.review_source(folder, probe["input"])
                    if (
                        not source.is_file()
                        or source.suffix.lower() not in art.VIDEOS
                        or source.is_relative_to(folder)
                    ):
                        raise ValueError("无法访问原片或原片位于渲染目录内")
                    if self.stopping:
                        raise ValueError("正在停止任务，请稍后重试")
                    if not (folder / "result.json").exists():
                        art.write(
                            folder,
                            "result.json",
                            dict(
                                video=str(source), qa_status="needs_review", review_reason=info["reason"]
                            ),
                        )
                atomic_write(folder / "review_summary.md", summary)
                art.write(folder, "cut-plan.json", plan)
                if confirm:
                    root = folder.parent if (folder.parent / "batch_summary.json").exists() else folder
                    self.approved.add(folder)
                    job = (root, 1, folder, lambda: self._render(folder, source, probe, plan, cfg))
                    if self.running:
                        self.queue.append(job)
                    else:
                        self._launch(*job)
            else:
                raise ValueError("审核动作无效")
            self.dirty.set()
            return dict(ok=True, queued=len(self.queue))

    async def _render(self, folder, source, probe, plan, cfg):
        with log.scope(video_id=source.name, directory=folder, secret=cfg.deepseek_api_key):
            log.emit("cut_nvenc", "人工确认，重新渲染", event="start")
            started = time.monotonic()
            result = art.read(folder, "result.json")
            opts = result.get("render_options") or {}
            cfg = replace(cfg, hwaccel=opts.get("hwaccel", cfg.hwaccel))
            try:
                async with DeepSeekClient(cfg) as client:
                    rv = await render_and_verify_loop(
                        source,
                        probe,
                        [],
                        [],
                        ScanCoverage(**plan["scan_coverage"]),
                        plan,
                        folder,
                        client,
                        PromptBuilder(cfg),
                        cfg,
                        user_confirmed=True,
                        fit_1080p=opts.get("fit_1080p"),
                        output_width=opts.get("output_width"),
                    )
                status = rv["qa_status"]
                reason = rv.get("review_reason") or rv.get("error")
            except Exception as exc:
                status, reason = "failed", log.redact(exc)
            latest = art.read(folder, "cut-plan.json")
            latest.update(
                qa_status="needs_review" if status == "failed" else status, review_reason=reason
            )
            art.write(folder, "cut-plan.json", latest)
            elapsed = int((time.monotonic() - started) * 1000)
            stages = result.setdefault("stage_ms", {})
            stages["total"] = stages.get("total", sum(stages.values())) + elapsed
            result["review_tokens"] = result.get("review_tokens", 0) + self.tokens
            result["review_ms"] = result.get("review_ms", 0) + elapsed
            result.update(
                video=str(source),
                qa_status=latest["qa_status"],
                review_reason=reason,
                error=reason if status == "failed" else None,
                removed_fraction=latest["removed_fraction"],
                cleaned_mp4=str(folder / "cleaned.mp4") if status == "passed" else None,
            )
            art.write(folder, "result.json", result)
            log.emit(
                "runner",
                reason or status,
                "ERROR" if status == "failed" else "INFO",
                elapsed,
                event="finish",
                status=status,
            )
