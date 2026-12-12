#!/usr/bin/env python3
"""Generate summary.json, report.md, and charts.png from a monitor/benchmark run."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return None if math.isnan(v) or math.isinf(v) else v
    except Exception:
        return None


def _stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"peak": None, "p95": None, "mean": None, "min": None}
    s = sorted(vals)
    n = len(s)
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    return {
        "peak": round(s[-1], 2),
        "p95": round(s[p95_idx], 2),
        "mean": round(sum(s) / n, 2),
        "min": round(s[0], 2),
    }


def _load_metrics(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            rows.append(raw)
    return rows


def _load_events(events_path: Path) -> List[Dict[str, Any]]:
    if not events_path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


NUMERIC_FIELDS = [
    "cpu_total_pct",
    "cpu_max_core_pct",
    "proc_cpu_pct_machine",
    "proc_cpu_cores",
    "ram_used_gb",
    "ram_pct",
    "proc_rss_mb",
    "gpu_util_pct",
    "gpu_proc_util_pct",
    "gpu_video_enc_pct",
    "gpu_video_dec_pct",
    "gpu_vram_used_mb",
    "gpu_shared_mb",
    "gpu_temp_c",
    "gpu_power_w",
    "disk_read_mb_s",
    "disk_write_mb_s",
    "active_ffmpeg_count",
    "active_python_count",
    "watch_dir_mb",
]


def _summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    res: Dict[str, Any] = {"samples": len(rows)}
    if rows:
        t0 = _to_float(rows[0].get("elapsed_s")) or 0.0
        t1 = _to_float(rows[-1].get("elapsed_s")) or 0.0
        res["duration_s"] = round(max(0.0, t1 - t0), 2)
    else:
        res["duration_s"] = 0.0
    for col in NUMERIC_FIELDS:
        vals = [v for r in rows if (v := _to_float(r.get(col))) is not None]
        res[col] = _stats(vals)
    return res


def _peak_attribution(rows: List[Dict[str, Any]], col: str) -> Optional[Dict[str, Any]]:
    best_val = None
    best_row = None
    for r in rows:
        v = _to_float(r.get(col))
        if v is not None and (best_val is None or v > best_val):
            best_val = v
            best_row = r
    if best_row is None:
        return None
    return {
        "value": round(best_val, 2),
        "elapsed_s": _to_float(best_row.get("elapsed_s")),
        "phase": best_row.get("phase", ""),
        "active_ffmpeg": _to_float(best_row.get("active_ffmpeg_count")),
    }


def _fmt(v: Optional[float], unit: str = "") -> str:
    if v is None:
        return "-"
    return f"{v:.2f}{unit}" if unit else f"{v:.2f}"


def _build_extrapolation(summary: Dict[str, Any], bench: Optional[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    ov = summary.get("overall", {})
    meta = summary.get("meta", {})
    hw = meta.get("hardware", {})
    logical = hw.get("cpu_logical_cores") or 1
    ram_total = hw.get("ram_total_gb") or 0
    has_dgpu = bool(hw.get("discrete_gpus"))

    # Determine tested peak concurrency
    tested_n = 5
    if bench and bench.get("rounds"):
        tested_n = max(int(r.get("concurrency", 1)) for r in bench["rounds"])
    elif meta.get("concurrency"):
        tested_n = int(meta["concurrency"])

    # Pick the round with highest concurrency for extrapolation if available
    ref_rss_mb = (ov.get("proc_rss_mb") or {}).get("peak") or 0.0
    ref_cores = (ov.get("proc_cpu_cores") or {}).get("peak") or 0.0
    ref_write = (ov.get("disk_write_mb_s") or {}).get("peak") or 0.0
    ref_dir_mb = (ov.get("watch_dir_mb") or {}).get("peak") or 0.0
    ref_vram_mb = (ov.get("gpu_vram_used_mb") or {}).get("peak") or 0.0

    scale = 100.0 / max(1, tested_n)
    est_cores_100 = round(ref_cores * scale, 1)
    est_ram_gb_100 = round((ref_rss_mb / 1024.0) * scale, 1)
    est_disk_gb_100 = round((ref_dir_mb / 1024.0) * scale, 1)
    est_write_100 = round(ref_write * scale, 1)

    lines.append(f"基于当前实测（参考并发数 `{tested_n}` 路），线性外推 **同时处理 100 个视频** 的资源需求量级：")
    lines.append("")
    lines.append(f"- **内存（RAM）**：任务进程树实测峰值 `{ref_rss_mb:.0f} MB`（约 `{ref_rss_mb / 1024:.2f} GB`）；"
                 f"若 100 路各自独立加载模型与 FFmpeg，预计净内存峰值约 **`{est_ram_gb_100} GB`**（建议预留 1.3x 余量）。")
    lines.append(f"- **CPU 算力**：任务实测最高等效占用 **`{ref_cores:.2f}` 核**（本机共 `{logical}` 线程）；"
                 f"纯 CPU 强行拉 100 并发约需 **`{est_cores_100}` 核** 才能不排队。")
    if ref_dir_mb > 0:
        lines.append(f"- **临时磁盘空间**：实测输出目录峰值 **`{ref_dir_mb:.1f} MB`**；"
                     f"100 并发若不边跑边清理中间抽帧图，临时盘瞬间峰值约 **`{est_disk_gb_100} GB`**，"
                     f"磁盘写入峰值外推约 **`{est_write_100} MB/s`**（强烈建议 NVMe SSD 或 RAMDisk，并每片复检后立即删帧）。")
    else:
        lines.append("- **临时磁盘空间**：按单个 2 分钟视频约 300 MB 抽帧缓存估算，100 并发建议准备 ≥ 50 GB 高速 NVMe 临时盘并及时清理中间帧。")

    if has_dgpu:
        lines.append(f"- **独显资源（当前已检出独显：{', '.join(hw['discrete_gpus'])}）**："
                     f"实测显存峰值 `{ref_vram_mb:.0f} MB`；100 路并发下请重点关注 NVENC 并发路数上限与显存容量。")
    else:
        lines.append("- **当前机器无独显（本轮为纯 CPU 基线）**：后续迁移到独显服务器并保持默认 `--hwaccel discrete` 后，请重跑同一压测命令对比。")

    lines.append("")
    lines.append("**100 路高并发独显架构建议（避免单机被打死）：**")
    lines.append("1. **分阶段池化限流（不要 100 个视频无脑同时进同一环节）**：把流水线拆成 `抽帧池` → `ASR 常驻 GPU 服务池` → `视觉判定池` → `独显 NVENC 渲染池`，100 个任务入队后按硬件最佳并发度流水线吞吐，反而比 100 路同时争抢快得多。")
    lines.append("2. **ASR 常驻模型**：`faster-whisper` 改单/多副本常驻 CUDA 服务，显存占用从 100x 降到 1～4x。")
    lines.append("3. **独显选型**：优先专业计算卡（如 NVIDIA L4 / A10 / L40，不限 NVENC 会话数）；若用消费卡（如 RTX 4090），将并发渲染池限制在 6～8 路，其余任务排队即可跑满吞吐。")
    return lines


def _generate_charts(
    out_dir: Path,
    rows: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> Optional[Path]:
    if len(rows) < 2:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    # Configure CJK font fallback so Chinese labels render cleanly on Windows/Linux/macOS
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False

    xs = [_to_float(r.get("elapsed_s")) or 0.0 for r in rows]
    phases = [r.get("phase", "") for r in rows]

    def series(col: str) -> List[float]:
        return [_to_float(r.get(col)) or 0.0 for r in rows]

    cpu_tot = series("cpu_total_pct")
    proc_cpu = series("proc_cpu_pct_machine")
    ram_used = series("ram_used_gb")
    proc_rss_gb = [v / 1024.0 for v in series("proc_rss_mb")]
    gpu_util = series("gpu_util_pct")
    gpu_enc = series("gpu_video_enc_pct")
    gpu_dec = series("gpu_video_dec_pct")
    gpu_vram_gb = [v / 1024.0 for v in series("gpu_vram_used_mb")]
    disk_r = series("disk_read_mb_s")
    disk_w = series("disk_write_mb_s")
    ff_cnt = series("active_ffmpeg_count")

    # Compute contiguous phase bands for background shading
    bands: List[Tuple[float, float, str]] = []
    if phases:
        cur_p = phases[0]
        start_x = xs[0]
        for i in range(1, len(phases)):
            if phases[i] != cur_p:
                bands.append((start_x, xs[i], cur_p))
                cur_p = phases[i]
                start_x = xs[i]
        bands.append((start_x, xs[-1], cur_p))

    palette = ["#eef6ff", "#fef6e7", "#eefaf0", "#f8eefc", "#fdf0f0", "#f0f4f8"]
    phase_colors: Dict[str, str] = {}
    for _, _, p in bands:
        if p and p not in phase_colors:
            phase_colors[p] = palette[len(phase_colors) % len(palette)]

    fig, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True, dpi=140)
    hw = meta.get("hardware", {})
    title = (
        f"资源监控曲线 | CPU: {hw.get('cpu_model', 'unknown')} ({hw.get('cpu_logical_cores', '?')}T) "
        f"| RAM: {hw.get('ram_total_gb', '?')}GB | GPU 后端: {meta.get('gpu_backend', 'none')}"
    )
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.992)

    def shade(ax, show_label: bool = False) -> None:
        ymax = ax.get_ylim()[1]
        for sx, ex, p in bands:
            if not p or p == "idle":
                continue
            ax.axvspan(sx, ex, color=phase_colors.get(p, "#f4f4f4"), alpha=0.55, zorder=0)
            if show_label and (ex - sx) >= max(1.0, (xs[-1] - xs[0]) * 0.04):
                ax.text(
                    (sx + ex) / 2.0, ymax * 0.96, p,
                    ha="center", va="top", fontsize=8, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.75, edgecolor="none"),
                )

    def mark_peak(ax, ys: List[float], label: str, unit: str) -> None:
        if not ys:
            return
        pk = max(ys)
        if pk <= 0:
            return
        idx = ys.index(pk)
        ax.scatter([xs[idx]], [pk], color="#d62728", s=32, zorder=5)
        ax.annotate(
            f"{label}峰值: {pk:.1f}{unit}",
            xy=(xs[idx], pk),
            xytext=(8, -12 if pk > ax.get_ylim()[1] * 0.8 else 8),
            textcoords="offset points",
            fontsize=8, color="#b22222", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="#d62728", lw=0.6),
        )

    # Panel 1: CPU
    ax0 = axes[0]
    ax0.plot(xs, cpu_tot, label="整机 CPU 总占用 (%)", color="#1f77b4", lw=1.6)
    ax0.plot(xs, proc_cpu, label="任务进程树 CPU 占整机 (%)", color="#ff7f0e", lw=1.4, linestyle="--")
    ax0.set_ylim(0, 108)
    ax0.set_ylabel("CPU (%)")
    ax0.grid(True, alpha=0.3)
    shade(ax0, show_label=True)
    mark_peak(ax0, cpu_tot, "整机CPU", "%")
    ax0.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Memory
    ax1 = axes[1]
    ax1.plot(xs, ram_used, label="整机已用内存 (GB)", color="#2ca02c", lw=1.6)
    ax1.plot(xs, proc_rss_gb, label="任务进程树净内存 RSS (GB)", color="#9467bd", lw=1.5)
    ax1.set_ylim(0, max(max(ram_used, default=1.0) * 1.18, 1.0))
    ax1.set_ylabel("内存 (GB)")
    ax1.grid(True, alpha=0.3)
    shade(ax1)
    mark_peak(ax1, proc_rss_gb, "任务内存", "GB")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 3: GPU & VRAM
    ax2 = axes[2]
    ax2.plot(xs, gpu_util, label="GPU 总利用率 (%)", color="#d62728", lw=1.6)
    ax2.plot(xs, gpu_enc, label="视频编码引擎 / NVENC (%)", color="#e377c2", lw=1.3, linestyle="--")
    ax2.plot(xs, gpu_dec, label="视频解码引擎 / NVDEC (%)", color="#17becf", lw=1.2, linestyle=":")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("GPU (%)")
    ax2.grid(True, alpha=0.3)
    shade(ax2)
    mark_peak(ax2, gpu_util, "GPU", "%")
    ax2_r = ax2.twinx()
    ax2_r.plot(xs, gpu_vram_gb, label="专用显存 (GB)", color="#8c564b", lw=1.2, alpha=0.8)
    ax2_r.set_ylim(0, max(max(gpu_vram_gb, default=0.5) * 1.25, 0.5))
    ax2_r.set_ylabel("显存 (GB)", color="#8c564b")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    # Panel 4: Disk I/O & Active FFmpeg
    ax3 = axes[3]
    ax3.plot(xs, disk_w, label="磁盘写入 (MB/s)", color="#d62728", lw=1.5)
    ax3.plot(xs, disk_r, label="磁盘读取 (MB/s)", color="#1f77b4", lw=1.2, alpha=0.85)
    ax3.set_ylim(0, max(max(disk_w + disk_r, default=10.0) * 1.2, 10.0))
    ax3.set_ylabel("磁盘吞吐 (MB/s)")
    ax3.set_xlabel("运行时间 (秒)")
    ax3.grid(True, alpha=0.3)
    shade(ax3)
    mark_peak(ax3, disk_w, "写入", "MB/s")
    ax3_r = ax3.twinx()
    ax3_r.step(xs, ff_cnt, where="post", label="活跃 FFmpeg 进程数", color="#2ca02c", lw=1.2, alpha=0.75)
    ax3_r.set_ylim(0, max(max(ff_cnt, default=1.0) + 2, 3))
    ax3_r.set_ylabel("FFmpeg 进程数", color="#2ca02c")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.975])
    chart_path = out_dir / "charts.png"
    fig.savefig(chart_path)
    plt.close(fig)
    return chart_path


def generate_all(out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    rows = _load_metrics(out_dir / "metrics.csv")
    events = _load_events(out_dir / "events.jsonl")
    meta = {}
    if (out_dir / "meta.json").is_file():
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    bench = None
    if (out_dir / "benchmark_results.json").is_file():
        bench = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))

    overall = _summarize_rows(rows)
    by_phase: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        p = r.get("phase") or "unknown"
        by_phase.setdefault(p, []).append(r)
    phase_summaries = {p: _summarize_rows(prs) for p, prs in by_phase.items()}

    peaks = {
        "cpu_total_pct": _peak_attribution(rows, "cpu_total_pct"),
        "proc_cpu_cores": _peak_attribution(rows, "proc_cpu_cores"),
        "proc_rss_mb": _peak_attribution(rows, "proc_rss_mb"),
        "gpu_util_pct": _peak_attribution(rows, "gpu_util_pct"),
        "gpu_video_enc_pct": _peak_attribution(rows, "gpu_video_enc_pct"),
        "gpu_vram_used_mb": _peak_attribution(rows, "gpu_vram_used_mb"),
        "disk_write_mb_s": _peak_attribution(rows, "disk_write_mb_s"),
        "watch_dir_mb": _peak_attribution(rows, "watch_dir_mb"),
    }

    summary: Dict[str, Any] = {
        "meta": meta,
        "overall": overall,
        "peak_attribution": peaks,
        "by_phase": phase_summaries,
        "events_count": len(events),
        "benchmark": bench,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    chart_path = _generate_charts(out_dir, rows, meta)

    # Render Markdown report
    hw = meta.get("hardware", {})
    gpus = hw.get("gpus") or []
    gpu_desc = ", ".join(
        f"{g.get('name')} ({'独显' if g.get('discrete') else '核显'})" for g in gpus
    ) or "未检出物理 GPU"

    md: List[str] = []
    md.append("# 视频处理性能监控与极限评估报告")
    md.append("")
    md.append("## 1. 测试环境与配置")
    md.append(f"- **主机 / 系统**：`{hw.get('hostname', '-')}` / `{hw.get('os', '-')}`")
    md.append(f"- **CPU**：`{hw.get('cpu_model', '-')}`（物理 `{hw.get('cpu_physical_cores', '-')}` 核 / 逻辑 `{hw.get('cpu_logical_cores', '-')}` 线程）")
    md.append(f"- **内存**：`{hw.get('ram_total_gb', '-')} GB`")
    md.append(f"- **GPU**：{gpu_desc}（监控后端：`{meta.get('gpu_backend', 'none')}`）")
    md.append(f"- **采样间隔 / 样本数 / 总时长**：`{meta.get('interval_s', '-')}s` / `{overall['samples']}` 条 / `{overall['duration_s']}s`")
    if bench:
        md.append(f"- **压测策略**：`hwaccel={bench.get('hwaccel')}` | 阶段=`{','.join(bench.get('stages', []))}` | 阶段同步对齐=`{bench.get('sync_stages')}` | Whisper模型=`{bench.get('model')}`")
    md.append("")

    md.append("## 2. 核心资源消耗极限值（整机 vs 任务净占用）")
    md.append("")
    md.append("| 指标 | 最高极限值 (Peak) | P95 | 均值 (Mean) | 峰值发生阶段 / 时刻 |")
    md.append("| :--- | :---: | :---: | :---: | :--- |")

    def row_md(title: str, col: str, unit: str) -> str:
        st = overall.get(col) or {}
        pk = peaks.get(col)
        where = f"`{pk['phase']}` @ {pk['elapsed_s']}s" if pk and pk.get("phase") else (
            f"@ {pk['elapsed_s']}s" if pk else "-"
        )
        return f"| {title} | **{_fmt(st.get('peak'), unit)}** | {_fmt(st.get('p95'), unit)} | {_fmt(st.get('mean'), unit)} | {where} |"

    md.append(row_md("整机 CPU 总占用", "cpu_total_pct", "%"))
    md.append(row_md("单核最高 CPU", "cpu_max_core_pct", "%"))
    md.append(row_md("任务进程树 CPU 占整机", "proc_cpu_pct_machine", "%"))
    md.append(row_md("任务进程树等效核数", "proc_cpu_cores", " 核"))
    md.append(row_md("整机已用内存", "ram_used_gb", " GB"))
    md.append(row_md("任务进程树净内存 (RSS)", "proc_rss_mb", " MB"))
    md.append(row_md("GPU 总利用率", "gpu_util_pct", "%"))
    md.append(row_md("GPU 视频编码引擎 / NVENC", "gpu_video_enc_pct", "%"))
    md.append(row_md("GPU 视频解码引擎 / NVDEC", "gpu_video_dec_pct", "%"))
    md.append(row_md("GPU 专用显存占用", "gpu_vram_used_mb", " MB"))
    md.append(row_md("GPU 共享显存占用", "gpu_shared_mb", " MB"))
    if (overall.get("gpu_temp_c") or {}).get("peak") is not None:
        md.append(row_md("GPU 温度", "gpu_temp_c", " °C"))
    if (overall.get("gpu_power_w") or {}).get("peak") is not None:
        md.append(row_md("GPU 功耗", "gpu_power_w", " W"))
    md.append(row_md("磁盘写入速率", "disk_write_mb_s", " MB/s"))
    md.append(row_md("磁盘读取速率", "disk_read_mb_s", " MB/s"))
    md.append(row_md("活跃 FFmpeg 进程数", "active_ffmpeg_count", ""))
    if (overall.get("watch_dir_mb") or {}).get("peak") is not None:
        md.append(row_md("输出目录磁盘峰值体积", "watch_dir_mb", " MB"))
    md.append("")

    if chart_path and chart_path.is_file():
        md.append("## 3. 资源时序曲线图")
        md.append("")
        md.append("![资源监控曲线](charts.png)")
        md.append("")

    if len(phase_summaries) > 1:
        md.append("## 4. 分阶段峰值拆解")
        md.append("")
        md.append("| 阶段 | 时长(s) | 整机CPU Peak | 任务等效核 Peak | 任务内存 Peak(MB) | GPU Peak | 编码引擎 Peak | 显存 Peak(MB) | 磁盘写 Peak(MB/s) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for p, ps in phase_summaries.items():
            if p == "idle":
                continue
            md.append(
                f"| `{p}` | {ps['duration_s']} | {_fmt(ps['cpu_total_pct']['peak'], '%')} | "
                f"{_fmt(ps['proc_cpu_cores']['peak'])} | {_fmt(ps['proc_rss_mb']['peak'])} | "
                f"{_fmt(ps['gpu_util_pct']['peak'], '%')} | {_fmt(ps['gpu_video_enc_pct']['peak'], '%')} | "
                f"{_fmt(ps['gpu_vram_used_mb']['peak'])} | {_fmt(ps['disk_write_mb_s']['peak'])} |"
            )
        md.append("")

    if bench and bench.get("rounds"):
        md.append("## 5. 并发压测轮次与耗时详情")
        md.append("")
        md.append("| 并发度 | 视频数 | 总耗时(s) | 均摊单视频耗时(s) | 成功/总数 | 实际渲染编码器 | 实际 ASR 设备 |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :--- | :--- |")
        for rd in bench["rounds"]:
            ok_cnt = sum(1 for w in rd.get("workers", []) if w.get("ok"))
            tot_cnt = len(rd.get("workers", []))
            encs = sorted({w.get("encoder_used") for w in rd.get("workers", []) if w.get("encoder_used")})
            asrs = sorted({w.get("asr_device") for w in rd.get("workers", []) if w.get("asr_device")})
            dur = rd.get("wall_s", 0.0)
            per_v = round(dur / max(1, tot_cnt), 2)
            md.append(
                f"| {rd['concurrency']} 并发 | {tot_cnt} | **{dur:.2f}** | {per_v:.2f} | "
                f"{ok_cnt}/{tot_cnt} | `{', '.join(encs) or '-'}` | `{', '.join(asrs) or '-'}` |"
            )
        md.append("")

    md.append("## 6. 100 并发容量推演与后期独显服务器建议")
    md.append("")
    md.extend(_build_extrapolation(summary, bench))
    md.append("")

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate report.md, summary.json, and charts.png")
    ap.add_argument("run_dir", help="directory containing metrics.csv and meta.json")
    args = ap.parse_args()
    out = Path(args.run_dir)
    if not (out / "metrics.csv").is_file():
        print("metrics.csv not found in: %s" % out, file=sys.stderr)
        return 2
    generate_all(out)
    print("Generated report -> %s" % (out / "report.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
