"""Read pipeline artifacts and compile human edits through the same plan gate."""

import json
import os
from pathlib import Path

from engines.cut import coverage_incomplete
from pipeline.models import ScanCoverage
from pipeline.plan_engine import build_cut_plan

from .secrets_store import atomic_write

VIDEOS = {".mp4", ".mov", ".mkv"}
DOCUMENTS = ("probe.json", "transcript.json", "cut-plan.json", "verify.json", "review_summary.md")


def allowed(path, *roots):
    p = Path(path).resolve()
    if not any(root and p.is_relative_to(Path(root).resolve()) for root in roots):
        raise PermissionError("路径不在授权目录内")
    if any(part.lower() in (".secrets", ".git") for part in p.parts):
        raise PermissionError("禁止访问私有目录")
    return p


def read(folder, name):
    path = allowed(folder / name, folder)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(folder, name, data):
    atomic_write(allowed(folder / name, folder), json.dumps(data, ensure_ascii=False, indent=2))


def review_source(folder, path):
    """A historical review reactivates only its recorded source, never sibling media."""
    source = Path(path).resolve()
    probe = read(folder, "probe.json")
    if (
        not probe.get("input")
        or Path(probe["input"]).resolve() != source
        or not (folder / "cut-plan.json").is_file()
        or source.suffix.lower() not in VIDEOS
        or run_info(folder)["status"] != "needs_review"
    ):
        raise PermissionError("原片与当前审核任务不匹配")
    return allowed(source, source.parent)


def run_info(folder, fallback=None):
    result = read(folder, "result.json") or fallback or {}
    plan = read(folder, "cut-plan.json")
    verify = read(folder, "verify.json")
    source = result.get("video") or read(folder, "probe.json").get("input")
    status = result.get("qa_status") or verify.get("qa_status") or plan.get("qa_status")
    reason = result.get("review_reason") or verify.get("reason") or plan.get("review_reason")
    if plan.get("qa_status") == "rejected":
        status = "rejected"
    cleaned = folder / "cleaned.mp4"
    if status == "passed" and not (
        verify.get("ok") is True
        and verify.get("qa_status") == "passed"
        and cleaned.is_file()
        and cleaned.resolve() == cleaned
        and cleaned.stat().st_size > 0
    ):
        status = "pending"
        reason = "成片缺失或复检未通过"
    rescan = (
        status == "needs_review" and bool(plan) and coverage_incomplete(plan.get("scan_coverage"))
    ) or (status == "blocked" and read(folder, "transcript.json").get("status") == "incomplete")
    stage = result.get("stage_ms", {})
    return dict(
        dir=str(folder),
        video=source,
        name=Path(source).name if source else folder.name,
        status=status,
        reason=reason,
        error=result.get("error"),
        fraction=plan.get("removed_fraction", 0),
        elapsed_s=stage.get("total", sum(stage.values())) / 1000,
        tokens=result.get("llm_stats", {}).get("total_tokens", 0),
        review_tokens=result.get("review_tokens", 0),
        review_s=result.get("review_ms", 0) / 1000,
        cleaned=str(cleaned) if status == "passed" else None,
        rescan=rescan,
    )


def batch_runs(folder, summary):
    """Use the latest per-video verdict, including any reviews after the original batch."""
    runs, seen = [], set()
    for item in summary.get("results", []):
        child = allowed(folder / Path(item["output_dir"]).name, folder)
        if child.parent != folder or child in seen:
            continue
        seen.add(child)
        runs.append(run_info(child, item))
    return runs


def rescan_sources(folder, root):
    runs = (
        r
        for b in history(root)["batches"]
        for r in b["runs"]
        if Path(b["dir"]) == folder or Path(r["dir"]) == folder
    )
    sources = []
    for run in runs:
        if not run["rescan"]:
            continue
        probe = read(Path(run["dir"]), "probe.json")
        source = Path(run["video"] or "").resolve()
        if not probe.get("input") or Path(probe["input"]).resolve() != source:
            raise ValueError(f"原片记录不匹配 · {run['name']}")
        if source.suffix.lower() not in VIDEOS or not source.is_file() or source.is_relative_to(folder):
            raise ValueError(f"无法访问原片 · {run['name']}")
        sources.append(source)
    if not sources:
        raise ValueError("没有需要补扫的视频")
    return list(dict.fromkeys(sources))


def export_files(folder):
    summary = read(folder, "batch_summary.json")
    if not summary:
        raise ValueError("请选择有效批次")
    files = []
    for run in batch_runs(folder, summary):
        if run["cleaned"]:
            path = allowed(run["cleaned"], folder)
            # Numbering keeps names distinct even for clips with the same stem.
            files.append((path, f"{len(files) + 1:03d}-{Path(run['name']).stem}.mp4"))
    if not files:
        raise ValueError("该批次没有复检通过的成片，请先补扫或完成抽审")
    return files


def history(root):
    batches, reports, reviews = [], [], []
    replacements = {}
    for path, dirs, names in os.walk(root):
        folder = allowed(path, root)
        dirs[:] = [
            n
            for n in dirs
            if n not in ("logs", "_work")
            and not n.startswith(".")
            and (folder / n).resolve().is_relative_to(folder)
        ]
        if "eval_report.json" in names:
            report = read(folder, "eval_report.json")
            if report:
                reports.append(
                    dict(dir=path, time=folder.stat().st_mtime, summaries=report["summaries"])
                )
            dirs.clear()
            continue
        summary = read(folder, "batch_summary.json") if "batch_summary.json" in names else {}
        if summary:
            runs = batch_runs(folder, summary)
            dirs.clear()
        elif {"result.json", "cut-plan.json"} & set(names):
            runs = [run_info(folder)]
            dirs.clear()
        else:
            continue
        # Only completed results for the same source supersede an earlier review.
        # A stopped/failed retry leaves the original actionable without editing its files.
        if summary.get("rescan_of"):
            for run in runs:
                if run["status"] in ("passed", "needs_review", "no_content", "rejected"):
                    replacements[(summary["rescan_of"], run["video"])] = folder.name
        batches.append(
            dict(
                dir=path,
                time=folder.stat().st_mtime,
                runs=runs,
                total=len(runs),
                is_batch=bool(summary),
                passed=sum(x["status"] == "passed" for x in runs),
                tokens=summary.get("llm_stats", {}).get("total_tokens", sum(x["tokens"] for x in runs))
                + sum(x["review_tokens"] for x in runs),
                elapsed_s=(
                    summary["elapsed_s"] + sum(x["review_s"] for x in runs)
                    if "elapsed_s" in summary
                    else sum(x["elapsed_s"] for x in runs)
                ),
            )
        )
    for batch in batches:
        for run in batch["runs"]:
            newer = replacements.get((run["dir"], run["video"])) or replacements.get(
                (batch["dir"], run["video"])
            )
            if newer and run["rescan"]:
                run.update(rescan=False, status="superseded", reason=f"已补扫 · {newer}", error=None)
            if run["status"] == "needs_review":
                reviews.append(run)
        batch["rescan_count"] = sum(r["rescan"] for r in batch["runs"])
    return dict(
        batches=sorted(batches, key=lambda x: -x["time"]),
        reviews=reviews,
        reports=sorted(reports, key=lambda x: -x["time"]),
    )


def detail(folder):
    docs = {}
    for name in DOCUMENTS:
        file = allowed(folder / name, folder)
        if file.is_file():
            docs[name] = file.read_text(encoding="utf-8") if name.endswith(".md") else read(folder, name)
    candidates = sorted(folder.glob("cleaned*.mp4"), key=lambda x: x.stat().st_mtime)
    sheets = read(folder, "sheets.json") or []
    if not sheets:
        sheets = [
            {"image_path": str(p)}
            for p in (folder / "_work").rglob("*.jpg")
            if "sheets" in str(p.parent) and not p.name.startswith("w_")
        ]
    return dict(
        documents=docs,
        sheets=sheets,
        candidate=str(candidates[-1]) if candidates else None,
        run=run_info(folder),
    )


def edit_plan(plan, probe, changes, cfg, confirm):
    duration = plan["source_duration_ms"]
    if probe.get("source_duration_ms") != duration:
        raise ValueError("计划与原片时长不一致")
    if confirm and coverage_incomplete(plan.get("scan_coverage")):
        raise ValueError("扫描不完整，需先补扫音轨和画面，再确认渲染")
    coverage = ScanCoverage(**plan["scan_coverage"])
    cuts, uncertain, edits = [], [], []
    if not isinstance(changes, list):
        raise ValueError("区间列表无效")
    for item in changes:
        start, end = item["start_ms"], item["end_ms"]
        decision = item.get("decision", "cut")
        if (
            type(start) != int
            or type(end) != int
            or not 0 <= start < end <= duration
            or decision not in ("cut", "review", "keep")
        ):
            raise ValueError("区间须在原片范围内，且起点早于终点")
        reason = str(item.get("reason") or "人工调整")[:300]
        interval = dict(start_ms=start, end_ms=end, reason=reason)
        edits.append(dict(interval, decision=decision))
        if decision == "review":
            uncertain.append(interval)
        if decision == "cut" or (decision == "review" and confirm):
            cuts.append((start, end, reason))
    updated, summary = build_cut_plan(
        probe, [], [], coverage, cfg, mode="auto", user_confirmed=confirm, extra_delete_intervals=cuts
    )
    updated["findings"] = plan["findings"]
    updated["manual_edits"] = edits
    if not confirm:
        updated.update(
            qa_status="needs_review",
            review_reason=plan.get("review_reason") or "manual",
            review_intervals=uncertain,
        )
    from engines.cut import evaluate_plan

    check = evaluate_plan(updated, cfg.workflow_settings, probe_info=probe)
    updated["validation_summary"] = check
    if confirm and not check["can_render"]:
        raise ValueError("计划无法渲染，请检查扫描覆盖、保留时长和音轨 · " + " ".join(check["errors"]))
    if not confirm:
        summary = "# 人工审核草稿（待复核）\n\n" + "\n".join(
            f"- {x['start_ms']}–{x['end_ms']} ms · {x['decision']} · {x['reason']}" for x in edits
        )
    return updated, summary
