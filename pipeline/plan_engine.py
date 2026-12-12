"""Deterministic Plan & Risk Engine.

Replaces error-prone LLM arithmetic with 100% deterministic interval math:
  - Maps audio utterance_ids + optional quote_span to exact word timestamps
  - Snaps audio cut edges to nearby inter-word silence pauses (+-150ms) without shrinking hit span
  - Applies channel buffers (visual_buffer_ms=250, audio_buffer_ms=300), clamps to [0, duration]
  - Merges overlaps/adjacent intervals (merge_gap_ms=200) and computes exact complement
  - Enforces SSOT risk gates: incomplete coverage, review_policy=hold, removed_fraction >= 0.5, no_content
  - Generates cut-plan.json and human-readable review_summary.md
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from engines.cut import complement, evaluate_plan, merge
from .config import PipelineConfig
from .models import Finding, Interval, ScanCoverage, Utterance, WordSpan


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    return "".join(c for c in norm if c.isalnum())


def align_quote_span_to_words(
    utterance: Utterance, quote_span: Optional[str]
) -> Tuple[int, int]:
    """Locate optional quote_span inside an utterance's word timestamps; fallback to full utterance."""
    if not quote_span or not utterance.words:
        return utterance.start_ms, utterance.end_ms

    target = _normalize_text(quote_span)
    if not target:
        return utterance.start_ms, utterance.end_ms

    # Build character-to-word-index map across normalized word tokens
    chars: List[str] = []
    word_idx_map: List[int] = []
    for wi, w in enumerate(utterance.words):
        for ch in _normalize_text(w.text):
            chars.append(ch)
            word_idx_map.append(wi)

    joined = "".join(chars)
    pos = joined.find(target)
    if pos < 0:
        return utterance.start_ms, utterance.end_ms

    first_w = word_idx_map[pos]
    last_w = word_idx_map[min(len(word_idx_map) - 1, pos + len(target) - 1)]
    return utterance.words[first_w].start_ms, utterance.words[last_w].end_ms


def snap_to_silence(
    start_ms: int,
    end_ms: int,
    all_words: Sequence[WordSpan],
    *,
    max_snap_ms: int = 150,
    min_pause_ms: int = 40,
) -> Tuple[int, int]:
    """Expand cut boundaries slightly to nearest inter-word pause midpoint within +-max_snap_ms.

    Never shrinks inside [start_ms, end_ms).
    """
    if max_snap_ms <= 0 or len(all_words) < 2:
        return start_ms, end_ms

    ordered = sorted(all_words, key=lambda w: (w.start_ms, w.end_ms))
    pauses: List[int] = []
    for i in range(1, len(ordered)):
        gap = ordered[i].start_ms - ordered[i - 1].end_ms
        if gap >= min_pause_ms:
            pauses.append((ordered[i - 1].end_ms + ordered[i].start_ms) // 2)

    if not pauses:
        return start_ms, end_ms

    # Left boundary: prefer pause <= start_ms within max_snap_ms
    left_cands = [p for p in pauses if start_ms - max_snap_ms <= p <= start_ms]
    new_s = max(left_cands) if left_cands else start_ms

    # Right boundary: prefer pause >= end_ms within max_snap_ms
    right_cands = [p for p in pauses if end_ms <= p <= end_ms + max_snap_ms]
    new_e = min(right_cands) if right_cands else end_ms

    return new_s, new_e


def audio_responses_to_findings(
    track_id: str,
    raw_findings: Sequence[Dict[str, Any]],
    utterances: Sequence[Utterance],
    cfg: PipelineConfig,
) -> List[Finding]:
    """Convert validated LLM AudioSemanticResponse findings into source-ms Findings."""
    utt_map = {u.utterance_id: u for u in utterances}
    all_words = [w for u in utterances for w in u.words]
    findings: List[Finding] = []

    for idx, rf in enumerate(raw_findings):
        uids = [u for u in (rf.get("utterance_ids") or []) if u in utt_map]
        if not uids:
            continue
        selected = sorted((utt_map[u] for u in uids), key=lambda x: x.start_ms)
        quote = rf.get("quote_span")
        if len(selected) == 1 and quote:
            s_ms, e_ms = align_quote_span_to_words(selected[0], quote)
        else:
            s_ms = selected[0].start_ms
            e_ms = selected[-1].end_ms

        s_ms, e_ms = snap_to_silence(
            s_ms, e_ms, all_words, max_snap_ms=cfg.audio_silence_snap_ms
        )
        findings.append(Finding(
            id=f"aud_{track_id.replace(':', '')}_{idx:04d}",
            start_ms=s_ms,
            end_ms=e_ms,
            channel="audio",
            track_id=track_id,
            category=str(rf["category"]),
            evidence=str(rf["evidence"]),
            decision=str(rf["decision"]),
            source_stage="audio_semantic",
        ))
    return findings


def _format_ms(ms: int) -> str:
    s, rem = divmod(max(0, int(ms)), 1000)
    m, s = divmod(s, 60)
    return f"{m:02d}:{s:02d}.{rem:03d}"


def build_cut_plan(
    probe_info: Dict[str, Any],
    visual_findings: Sequence[Finding],
    audio_findings: Sequence[Finding],
    scan_coverage: ScanCoverage,
    cfg: PipelineConfig,
    *,
    mode: str = "auto",
    user_confirmed: bool = False,
    extra_delete_intervals: Optional[Sequence[Tuple[int, int, str]]] = None,
    pass_num: int = 1,
) -> Tuple[Dict[str, Any], str]:
    """Compile findings + coverage into a strictly valid cut-plan.json and Markdown summary."""
    settings = cfg.workflow_settings or {}
    dur = int(probe_info.get("source_duration_ms") or 0)
    vis_buf = int(settings.get("visual_buffer_ms", 250))
    aud_buf = int(settings.get("audio_buffer_ms", 300))
    merge_gap = int(settings.get("merge_gap_ms", 200))
    removal_thres = float(settings.get("review_if_removed_fraction_at_least", 0.5))
    review_policy = str(settings.get("review_policy", "hold"))

    all_findings = list(visual_findings) + list(audio_findings)
    raw_cut_pairs: List[Tuple[int, int]] = []
    raw_cut_reasons: List[Tuple[int, int, str]] = []
    review_intervals: List[Interval] = []

    for f in all_findings:
        buf = vis_buf if f.channel == "visual" else aud_buf
        s = max(0, int(f.start_ms) - buf)
        e = min(dur, int(f.end_ms) + buf)
        if e <= s:
            continue
        reason = f"[{f.channel}/{f.category}] {f.evidence}"
        if f.decision == "cut":
            raw_cut_pairs.append((s, e))
            raw_cut_reasons.append((s, e, reason))
        elif f.decision == "review":
            if review_policy == "cut":
                raw_cut_pairs.append((s, e))
                raw_cut_reasons.append((s, e, reason + " (review_policy=cut)"))
            else:
                review_intervals.append(Interval(
                    start_ms=s, end_ms=e, reason=reason,
                    decision_source=f"{f.source_stage or f.channel}: uncertain",
                ))

    for xs, xe, xreason in (extra_delete_intervals or []):
        s, e = max(0, int(xs)), min(dur, int(xe))
        if e > s:
            raw_cut_pairs.append((s, e))
            raw_cut_reasons.append((s, e, xreason))

    merged_deletes = merge(raw_cut_pairs, merge_gap)
    keep_pairs = complement(merged_deletes, dur)

    # Optional tiny keep-fragment absorption (disabled by default: min_keep_segment_ms=0)
    if cfg.min_keep_segment_ms > 0 and keep_pairs:
        tiny = [(ks, ke) for ks, ke in keep_pairs if (ke - ks) < cfg.min_keep_segment_ms]
        if tiny:
            merged_deletes = merge(list(merged_deletes) + tiny, merge_gap)
            keep_pairs = complement(merged_deletes, dur)

    delete_objs = []
    for ds, de in merged_deletes:
        matched_reasons = [r for rs, re_, r in raw_cut_reasons if not (re_ <= ds or rs >= de)]
        delete_objs.append({
            "start_ms": ds,
            "end_ms": de,
            "reason": "; ".join(dict.fromkeys(matched_reasons))[:300] or "commercial overlay",
        })

    keep_objs = [{"start_ms": ks, "end_ms": ke, "reason": "keep"} for ks, ke in keep_pairs]

    # Explicit subtitle stream accounting
    dropped_streams: List[Dict[str, str]] = []
    for st in (probe_info.get("subtitle_tracks") or []):
        if cfg.subtitle_policy == "drop_and_log":
            dropped_streams.append({
                "track_id": st,
                "reason": "soft subtitle not segmented/re-verified; explicitly dropped per subtitle_policy",
            })

    total_deleted = sum(de - ds for ds, de in merged_deletes)
    removed_fraction = (total_deleted / dur) if dur > 0 else 0.0
    incomplete = (
        scan_coverage.visual != "complete"
        or any(v in ("incomplete", "pending_session_review") for v in scan_coverage.audio_tracks.values())
        or bool(scan_coverage.incomplete_intervals)
    )

    # Deterministic QA status gate
    review_reason = None
    if mode == "preview":
        qa_status = "preview"
    elif not keep_pairs:
        qa_status = "no_content"
        review_reason = "no_keep_intervals"
    elif incomplete:
        qa_status = "needs_review"
        review_reason = "scan_coverage_incomplete"
    elif review_intervals and review_policy == "hold" and not user_confirmed:
        qa_status = "needs_review"
        review_reason = "review_intervals_present"
    elif removed_fraction >= removal_thres and not user_confirmed:
        qa_status = "needs_review"
        review_reason = f"removed_fraction_{removed_fraction:.3f}_ge_{removal_thres}"
    else:
        qa_status = "passed"

    plan: Dict[str, Any] = {
        "source_duration_ms": dur,
        "pass_num": pass_num,
        "scan_coverage": scan_coverage.to_dict(),
        "findings": [f.to_plan_dict() for f in all_findings],
        "delete_intervals": delete_objs,
        "keep_intervals": keep_objs,
        "review_intervals": [r.to_dict() for r in review_intervals],
        "dropped_streams": dropped_streams,
        "qa_status": qa_status,
        "mode": mode,
        "removed_fraction": round(removed_fraction, 4),
    }
    if user_confirmed:
        plan["user_confirmed"] = True
    if review_reason:
        plan["review_reason"] = review_reason

    # Sanity-check against engines.cut.evaluate_plan
    ev = evaluate_plan(plan, settings, probe_info=probe_info, confirm_high_removal=user_confirmed)
    plan["validation_summary"] = ev

    # Build human-readable review summary Markdown
    md_lines = [
        f"# 裁剪审核清单（Pass {pass_num}）",
        "",
        f"- **片长**：{_format_ms(dur)} (`{dur}ms`)",
        f"- **模式**：`{mode}`" + ("（未渲染）" if mode == "preview" else ""),
        f"- **QA 状态**：`{qa_status}`" + (f"（原因：`{review_reason}`）" if review_reason else ""),
        f"- **删减比例**：`{removed_fraction * 100:.1f}%`（共删除 `{len(delete_objs)}` 段，保留 `{len(keep_objs)}` 段）",
        "",
        "## 待删除区间（delete_intervals）",
    ]
    if delete_objs:
        for i, d in enumerate(delete_objs, start=1):
            md_lines.append(
                f"{i}. `{_format_ms(d['start_ms'])} - {_format_ms(d['end_ms'])}` "
                f"(`{d['start_ms']}..{d['end_ms']}ms`)：{d['reason']}"
            )
    else:
        md_lines.append("- 无删除区间")

    if review_intervals:
        md_lines.append("\n## 待人工复核区间（review_intervals）")
        for i, r in enumerate(review_intervals, start=1):
            md_lines.append(
                f"{i}. `{_format_ms(r.start_ms)} - {_format_ms(r.end_ms)}`: {r.reason}"
            )

    if scan_coverage.incomplete_intervals:
        md_lines.append("\n## 未完整覆盖区间（incomplete_intervals）")
        for s_ms, e_ms in scan_coverage.incomplete_intervals:
            md_lines.append(f"- `{_format_ms(s_ms)} - {_format_ms(e_ms)}`")

    return plan, "\n".join(md_lines) + "\n"
