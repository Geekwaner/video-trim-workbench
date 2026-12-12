#!/usr/bin/env python3
"""Pure-stdlib unit tests for Phase 1 pipeline components (zero external deps required)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.cut import build_time_map, map_cleaned_interval_to_source
from pipeline.config import load_config
from pipeline.models import Finding, ScanCoverage, SheetCell, SheetMeta, Utterance, WordSpan
from pipeline.plan_engine import align_quote_span_to_words, build_cut_plan, snap_to_silence
from pipeline.preprocess import (
    _WATCH_SIDE,
    detect_flash_windows_from_frames,
    parse_showinfo_timestamps,
    sample_filter,
)
from pipeline.prompt_builder import (
    PromptBuilder,
    validate_audio_response,
    validate_coarse_response,
    validate_refine_response,
)


class TestPreprocessPrecision(unittest.TestCase):
    def test_fraction_pts_parsing(self) -> None:
        log = (
            "[Parsed_showinfo_1 @ 000] [showinfo@fps @ 000] config in time_base: 1/90000, frame_rate: 30/1\n"
            "[Parsed_showinfo_1 @ 000] [showinfo@fps @ 000] n:   0 pts:      0 pts_time:0\n"
            "[Parsed_showinfo_1 @ 000] [showinfo@fps @ 000] n:   1 pts:  60000 pts_time:0.666667\n"
            "[Parsed_showinfo_1 @ 000] [showinfo@fps @ 000] n:   2 pts: 120000 pts_time:1.33333\n"
        )
        ts = parse_showinfo_timestamps(log, ["fps"])
        self.assertEqual(ts["fps"], [0, 667, 1333])

    def test_non_monotonic_pts_raises(self) -> None:
        log = (
            "[showinfo@fps @ 000] config in time_base: 1/1000\n"
            "[showinfo@fps @ 000] n:   0 pts: 500\n"
            "[showinfo@fps @ 000] n:   1 pts: 400\n"
        )
        with self.assertRaises(ValueError):
            parse_showinfo_timestamps(log, ["fps"])

    def test_sample_filter_format(self) -> None:
        f = sample_filter(1.5, 0)
        self.assertIn("isnan(prev_selected_t)", f)
        self.assertIn("*1.5+0.000001", f)

    def test_overlay_watch_detects_short_flash(self) -> None:
        # 160x160 RGB24 gray background; flash bright white patch in top-left 20x20 block for 3 frames
        bg = bytearray([128] * (_WATCH_SIDE * _WATCH_SIDE * 3))
        flash = bytearray(bg)
        for y in range(20):
            for x in range(20):
                off = (y * _WATCH_SIDE + x) * 3
                flash[off : off + 3] = b"\xff\xff\xff"

        # 12fps -> ~83ms per frame; frames 0..3 bg, 4..6 flash (250ms), 7..10 bg
        frames = [bytes(bg)] * 4 + [bytes(flash)] * 3 + [bytes(bg)] * 4
        pts = [i * 83 for i in range(len(frames))]
        wins = detect_flash_windows_from_frames(
            frames, pts, fps=12.0, max_flash_ms=1000, min_changed_pixels=10
        )
        self.assertEqual(len(wins), 1)
        self.assertEqual(wins[0].start_ms, 4 * 83)
        self.assertEqual(wins[0].end_ms, 7 * 83)
        self.assertIn(0, wins[0].blocks)

    def test_overlay_watch_ignores_static(self) -> None:
        bg = bytes([128] * (_WATCH_SIDE * _WATCH_SIDE * 3))
        frames = [bg] * 10
        pts = [i * 83 for i in range(10)]
        wins = detect_flash_windows_from_frames(frames, pts, fps=12.0)
        self.assertEqual(wins, [])


class TestTimeMapAndPlanEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()

    def test_time_map_cross_splice_inverse(self) -> None:
        tm = build_time_map([(0, 2000), (3500, 7000), (9000, 12000)], 12000)
        self.assertEqual(tm["splice_points_ms"], [2000, 5500])
        self.assertEqual(tm["cleaned_duration_ms"], 8500)
        # Span across both splice points
        mapped = map_cleaned_interval_to_source(tm, 1800, 6000)
        self.assertEqual(mapped, [(1800, 2000), (3500, 7000), (9000, 9500)])

    def test_quote_span_alignment_and_silence_snap(self) -> None:
        words = [
            WordSpan("今", 1000, 1150),
            WordSpan("天", 1150, 1300),
            # 120ms pause -> midpoint 1360
            WordSpan("到", 1420, 1550),
            WordSpan("手", 1550, 1700),
            WordSpan("九", 1700, 1850),
            WordSpan("十", 1850, 2000),
            WordSpan("九", 2000, 2150),
            # 100ms pause -> midpoint 2200
            WordSpan("很", 2250, 2400),
            WordSpan("划", 2400, 2550),
            WordSpan("算", 2550, 2700),
        ]
        utt = Utterance("U001", 1000, 2700, "今天，到手九十九，很划算。", words=words)
        s, e = align_quote_span_to_words(utt, "到手九十九")
        self.assertEqual((s, e), (1420, 2150))
        snapped_s, snapped_e = snap_to_silence(s, e, words, max_snap_ms=150)
        self.assertEqual(snapped_s, 1360)
        self.assertEqual(snapped_e, 2200)

    def test_plan_engine_gates_and_user_confirmed(self) -> None:
        probe = {"source_duration_ms": 10000, "audio_tracks": ["a:0"], "subtitle_tracks": ["s:0"]}
        cov = ScanCoverage(visual="complete", audio_tracks={"a:0": "complete"})
        vis = [Finding("v1", 1000, 7000, "visual", "f000001", "product_price", "¥99", "cut")]

        # >50% removed -> needs_review by default
        plan, _ = build_cut_plan(probe, vis, [], cov, self.cfg, mode="auto", user_confirmed=False)
        self.assertEqual(plan["qa_status"], "needs_review")
        self.assertFalse(plan["validation_summary"]["can_render"])
        self.assertEqual(len(plan["dropped_streams"]), 1)

        # Human confirmation unlocks render
        plan_ok, _ = build_cut_plan(probe, vis, [], cov, self.cfg, mode="auto", user_confirmed=True)
        self.assertEqual(plan_ok["qa_status"], "passed")
        self.assertTrue(plan_ok["validation_summary"]["can_render"])

        # Incomplete coverage always blocks passed
        bad_cov = ScanCoverage(visual="incomplete", audio_tracks={"a:0": "complete"}, incomplete_intervals=[[0, 1000]])
        plan_inc, _ = build_cut_plan(probe, [], [], bad_cov, self.cfg, mode="auto", user_confirmed=True)
        self.assertEqual(plan_inc["qa_status"], "needs_review")
        self.assertFalse(plan_inc["validation_summary"]["can_render"])


class TestPromptBuilderAndValidators(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.pb = PromptBuilder(self.cfg)
        self.sheet = SheetMeta(
            sheet_id="coarse_000",
            grid=(3, 2),
            image_path="",
            cells=[
                SheetCell(1, "f000000", 0, 0, 667, "fps"),
                SheetCell(2, "f000001", 667, 667, 1333, "fps"),
            ],
        )

    def test_ssot_price_exclusion_and_homophones(self) -> None:
        msgs = self.pb.build_audio_semantic_messages(
            "a:0", [Utterance("U001", 0, 2000, "今天只要十九块酒还送运费鲜")]
        )
        sys_txt = msgs[0]["content"]
        self.assertIn("一杯奶茶钱", sys_txt)
        self.assertIn("运费鲜", sys_txt)
        self.assertIn("块酒", sys_txt)

    def test_coarse_validator_catches_frame_id_mismatch(self) -> None:
        good = {
            "sheet_id": "coarse_000",
            "hits": [{
                "cell_index": 2,
                "frame_id": "f000001",
                "category": "product_price",
                "decision": "cut",
                "region": "bottom_left",
                "evidence": "99元",
            }],
        }
        self.assertTrue(validate_coarse_response(good, self.sheet)[0])

        bad = {
            "sheet_id": "coarse_000",
            "hits": [{
                "cell_index": 2,
                "frame_id": "f000000",  # wrong frame_id for cell #2!
                "category": "product_price",
                "decision": "cut",
                "region": "bottom_left",
                "evidence": "99元",
            }],
        }
        self.assertFalse(validate_coarse_response(bad, self.sheet)[0])

    def test_refine_and_audio_validators(self) -> None:
        ref_ok = {
            "edge_type": "start_edge",
            "boundary_frame_id": "f000001",
            "all_hit": False,
            "none_hit": False,
            "decision": "cut",
            "reason": "appears on frame 2",
        }
        self.assertTrue(validate_refine_response(ref_ok, self.sheet)[0])

        utts = [Utterance("U001", 0, 2000, "到手99")]
        aud_bad = {
            "track_id": "a:0",
            "findings": [{
                "utterance_ids": ["U999"],
                "quote_span": None,
                "category": "product_price",
                "decision": "cut",
                "evidence": "到手99",
            }],
        }
        self.assertFalse(validate_audio_response(aud_bad, utts, "a:0")[0])


if __name__ == "__main__":
    unittest.main()
