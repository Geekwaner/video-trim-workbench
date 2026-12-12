"""Offline regression cases for incomplete scans and rendering."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from engines._runtime import NvencSlotLock
from engines.cut import render
from pipeline.asr_service import FasterWhisperService, create_asr_service
from pipeline.config import PipelineConfig
from pipeline.llm_client import DeepSeekClient, ValidationExhaustedError
from pipeline.models import SheetCell, SheetMeta
from pipeline.prompt_builder import (
    sheet_constraints,
    validate_coarse_response,
    validate_refine_response,
)
from pipeline.runner import run_single_video


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = PipelineConfig(cache_root=self.root)
        self.sheet = SheetMeta(
            "demo",
            (2, 1),
            "",
            [
                SheetCell(1, "f000012", 0, 0, 50, "fps"),
                SheetCell(2, "f000013", 50, 50, 100, "fps"),
            ],
        )

    def test_missing_funasr_prefers_cached_whisper_without_changing_settings(self):
        with (
            patch(
                "pipeline.asr_service.importlib.util.find_spec",
                side_effect=lambda m: True if m == "faster_whisper" else None,
            ),
            patch(
                "engines._runtime.cached_model_path",
                side_effect=lambda m: self.root if m == "base" else None,
            ),
        ):
            service = create_asr_service(self.cfg)
        self.assertIsInstance(service, FasterWhisperService)
        self.assertEqual((service.cfg.whisper_model, service.cfg.asr_device), ("base", "cpu"))
        self.assertEqual((self.cfg.asr_backend, self.cfg.whisper_model), ("funasr", "small"))

    def test_failed_transcription_blocks_before_any_model_request(self):
        asr = Mock()
        asr.transcribe_all_tracks.return_value = dict(
            status="incomplete",
            tracks=[dict(track_id="a:0", status="failed", reason="missing dependency")],
        )
        client = AsyncMock()
        with (
            patch("pipeline.runner.probe_video", return_value=dict(ok=True, audio_tracks=["a:0"])),
            patch(
                "pipeline.runner.run_coarse_preprocess",
                return_value=SimpleNamespace(audio_wavs={}, sheets=[]),
            ),
            patch("pipeline.runner.run_vision_funnel") as vision,
        ):
            result = asyncio.run(
                run_single_video(self.root / "movie.mp4", self.root / "run", self.cfg, client, asr)
            )
        self.assertEqual(result.qa_status, "blocked")
        self.assertIn("missing dependency", result.error)
        vision.assert_not_called()
        client.call_json_with_validation.assert_not_called()

    def test_regions_and_padding_do_not_excuse_frame_mismatches(self):
        hit = dict(
            cell_index=1,
            frame_id="f0000012",
            region="left_middle",
            decision="review",
            category="product_price",
            evidence="99",
        )
        for region in (
            "left_middle",
            "right_center",
            "bottom_center",
            "top_center",
            "center_upper",
            "center_right",
        ):
            hit["region"] = region
            self.assertTrue(validate_coarse_response({"hits": [hit]}, self.sheet)[0])
            self.assertEqual(hit["frame_id"], "f000012")
            self.assertEqual(hit["decision"], "review")
        for change in (
            dict(frame_id="f0000013"),
            dict(frame_id="s000012"),
            dict(region="unknown"),
            dict(decision="none"),
        ):
            self.assertFalse(validate_coarse_response({"hits": [dict(hit, **change)]}, self.sheet)[0])

    def test_edge_aliases_require_consistent_flags_and_anchors(self):
        def valid(d):
            return validate_refine_response(d, self.sheet, "end_edge")[0]

        no_edge = dict(
            edge_type="end_edge",
            boundary_frame_id=None,
            all_hit=False,
            none_hit=True,
            decision="no_hit",
            reason="",
        )
        for decision in ("none", "keep", "no_hit", "no_cut", "review"):
            self.assertTrue(valid(dict(no_edge, decision=decision)))
        for change in (
            dict(all_hit=True),
            dict(none_hit="true"),
            dict(none_hit=False),
            dict(edge_type="start_edge"),
            dict(boundary_frame_id="f000012"),
        ):
            self.assertFalse(valid(dict(no_edge, **change)))
        edge = dict(
            no_edge, none_hit=False, all_hit=True, decision="all_hit", boundary_frame_id="f0000013"
        )
        self.assertTrue(valid(edge))
        self.assertEqual(edge["boundary_frame_id"], "f000013")
        self.assertFalse(valid(dict(edge, boundary_frame_id="f000012")))
        self.assertFalse(valid(dict(edge, decision="no_cut")))

    def test_format_reminder_preserves_cache_and_retries_bad_anchors(self):
        client = DeepSeekClient(self.cfg)
        messages = [dict(role="system", content="base")]
        instructions = sheet_constraints(self.sheet)

        def run():
            return asyncio.run(
                client.call_json_with_validation(
                    messages,
                    lambda d: validate_coarse_response(d, self.sheet),
                    cache_tag="coarse",
                    format_hint=instructions,
                )
            )

        with patch.object(client, "_raw_chat_completion", return_value=('{"hits":[{}]}', {})) as request:
            with self.assertRaises(ValidationExhaustedError):
                run()
            self.assertEqual(request.await_count, 2)
            self.assertIn("#1=f000012", request.await_args.args[0][0]["content"])
            self.assertEqual(messages[0]["content"], "base")
            key = client._compute_cache_key(messages, "coarse")
            self.assertIsNone(client._load_cache(key))
            client._save_cache(key, dict(hits=[]))
            self.assertEqual(run(), {"hits": []})
            self.assertEqual(request.await_count, 2)

    def test_slot_directory_is_not_writable(self):
        lock = NvencSlotLock(lock_dir=self.root, max_slots=2)
        with patch("builtins.open", side_effect=PermissionError), self.assertRaises(PermissionError):
            lock.acquire()

    def test_nvenc_permission_error_only_uses_cpu(self):
        encoder = dict(hardware=True, codec="h264_nvenc")
        with (
            patch("engines.cut.select_video_encoder", return_value=encoder),
            patch("engines.cut.NvencSlotLock.acquire", side_effect=PermissionError("denied")),
            patch(
                "engines.cut._render_segments",
                return_value=(None, dict(stage="segment", index=0, error="stub")),
            ) as segments,
        ):
            render(
                "clip.mp4",
                dict(source_duration_ms=1000, keep_intervals=[dict(start_ms=0, end_ms=1000)]),
                self.root / "test.mp4",
                {},
                probe_info={},
            )
        segments.assert_called_once()
        self.assertEqual(segments.call_args.args[5]["codec"], "libx264")
