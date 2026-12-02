"""Multi-object tracking with ByteTrack (Ultralytics implementation, used standalone).

Used standalone (not via `model.track`) so detections can be filtered first, e.g. to drop
people standing on adjacent pitches before they get track IDs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from pitch_eye.detection.detections import BoolArray, Detections, FloatArray, IntArray

os.environ.setdefault("YOLO_AUTOINSTALL", "false")


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    high_thresh: float = 0.25  # detections above this start / continue tracks
    low_thresh: float = 0.1  # weaker detections only continue existing tracks
    new_track_thresh: float = 0.3
    match_thresh: float = 0.8
    lost_buffer_s: float = 2.0  # keep a lost track this long before dropping its ID


class _ByteTrackInput:
    """Adapter exposing what BYTETracker reads: conf, cls, xywh, xyxy, boolean indexing."""

    def __init__(self, dets: Detections) -> None:
        self.conf = dets.confidence.astype(np.float32)
        self.cls = dets.class_id.astype(np.float32)
        self.xyxy = dets.xyxy.astype(np.float32)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.column_stack([self.xyxy[:, :2] + wh / 2, wh]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: BoolArray | IntArray) -> _ByteTrackInput:
        out = object.__new__(_ByteTrackInput)
        out.conf, out.cls = self.conf[mask], self.cls[mask]
        out.xyxy, out.xywh = self.xyxy[mask], self.xywh[mask]
        return out


class PlayerTracker:
    """Assign stable track IDs to detections across frames."""

    def __init__(self, fps: float, config: TrackerConfig | None = None) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker

        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        cfg = config or TrackerConfig()
        self._tracker = BYTETracker(  # type: ignore[no-untyped-call]  # untyped upstream
            SimpleNamespace(
                track_high_thresh=cfg.high_thresh,
                track_low_thresh=cfg.low_thresh,
                new_track_thresh=cfg.new_track_thresh,
                match_thresh=cfg.match_thresh,
                track_buffer=max(1, round(cfg.lost_buffer_s * fps)),
                fuse_score=True,
            )
        )

    def update(self, dets: Detections) -> Detections:
        """Return the currently tracked objects (subset of `dets`, with track_id set)."""
        rows: FloatArray = np.asarray(self._tracker.update(_ByteTrackInput(dets)), dtype=np.float64)
        if rows.size == 0:
            return Detections.empty()
        # rows: [x1, y1, x2, y2, track_id, score, cls, idx]
        return Detections.create(
            xyxy=rows[:, :4],
            confidence=rows[:, 5],
            class_id=rows[:, 6].astype(np.int64),
            track_id=rows[:, 4].astype(np.int64),
        )
