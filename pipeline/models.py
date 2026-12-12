"""Pure-stdlib strongly typed data contracts shared across all pipeline stages."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FrameRecord:
    frame_id: str
    file: str
    pts_ms: int
    source: str  # "fps" | "scene" | "window" | "early_exit"
    cover_start_ms: int = 0
    cover_end_ms: int = 0
    path: str = ""

    def __post_init__(self) -> None:
        if self.cover_start_ms == 0 and self.pts_ms > 0:
            self.cover_start_ms = self.pts_ms
        if self.cover_end_ms <= self.cover_start_ms:
            self.cover_end_ms = self.cover_start_ms + 1


@dataclass
class SheetCell:
    cell_index: int
    frame_id: str
    pts_ms: int
    cover_start_ms: int
    cover_end_ms: int
    source: str
    is_roi: bool = False
    roi_region: Optional[str] = None


@dataclass
class SheetMeta:
    sheet_id: str
    grid: Tuple[int, int]  # (cols, rows)
    image_path: str
    cells: List[SheetCell] = field(default_factory=list)

    @property
    def span_ms(self) -> Tuple[int, int]:
        if not self.cells:
            return (0, 0)
        return (
            min(c.cover_start_ms for c in self.cells),
            max(c.cover_end_ms for c in self.cells),
        )

    def cell_by_index(self, idx: int) -> Optional[SheetCell]:
        for c in self.cells:
            if c.cell_index == idx:
                return c
        return None

    def cell_by_frame_id(self, frame_id: str) -> Optional[SheetCell]:
        for c in self.cells:
            if c.frame_id == frame_id:
                return c
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sheet_id": self.sheet_id,
            "grid": list(self.grid),
            "image_path": self.image_path,
            "cells": [asdict(c) for c in self.cells],
        }


@dataclass
class OverlayWindow:
    start_ms: int
    end_ms: int
    blocks: List[int] = field(default_factory=list)


@dataclass
class WordSpan:
    text: str
    start_ms: int
    end_ms: int


@dataclass
class Utterance:
    utterance_id: str
    start_ms: int
    end_ms: int
    text: str
    words: List[WordSpan] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "utterance_id": self.utterance_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "words": [asdict(w) for w in self.words],
        }


@dataclass
class Finding:
    id: str
    start_ms: int
    end_ms: int
    channel: str       # "visual" | "audio"
    track_id: str      # frame_id for visual; "a:0" for audio
    category: str      # "shopping_cart" | "product_price" | "shipping_insurance"
    evidence: str
    decision: str      # "cut" | "review" | "keep"
    region: Optional[str] = None
    source_stage: str = ""

    def to_plan_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "channel": self.channel,
            "track_id": self.track_id,
            "category": self.category,
            "evidence": self.evidence,
            "decision": self.decision,
        }


@dataclass
class Interval:
    start_ms: int
    end_ms: int
    reason: str = ""
    decision_source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "start_ms": int(self.start_ms),
            "end_ms": int(self.end_ms),
            "reason": self.reason,
        }
        if self.decision_source is not None:
            d["decision_source"] = self.decision_source
        return d


@dataclass
class ScanCoverage:
    visual: str = "incomplete"  # "complete" | "incomplete"
    audio_tracks: Dict[str, str] = field(default_factory=dict)
    incomplete_intervals: List[List[int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "visual": self.visual,
            "audio_tracks": dict(self.audio_tracks),
            "incomplete_intervals": [list(x) for x in self.incomplete_intervals],
        }


@dataclass
class VideoRunResult:
    video: str
    output_dir: str
    qa_status: str
    mode: str
    cleaned_mp4: Optional[str] = None
    cut_plan_path: Optional[str] = None
    removed_fraction: float = 0.0
    passes: int = 0
    stage_ms: Dict[str, int] = field(default_factory=dict)
    llm_stats: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    review_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
