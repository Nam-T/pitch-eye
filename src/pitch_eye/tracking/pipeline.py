"""Video -> detections (cached) -> team colors -> team-aware tracks -> pitch coordinates.

Two steps so the slow one runs once:
1. `detect_video`: YOLO on every frame, keep people whose feet are on the pitch, read their
   torso color. Saved as a DetectionCache.
2. `track_detections`: learn the two bib colors from the detections, then track with
   team-aware ByteTrack. Seconds, so it can be tuned and re-run freely.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from pitch_eye.calibration import Calibration, pitch_mask
from pitch_eye.detection.cache import DetectionCache, DetectionCacheBuilder
from pitch_eye.detection.detections import Detections, FloatArray, points_in_mask
from pitch_eye.ingest import iter_frames, probe
from pitch_eye.ingest.video import BGRImage
from pitch_eye.tracking.colors import TORSO_FEATURES, torso_colors
from pitch_eye.tracking.table import MIN_TORSO_SATURATION
from pitch_eye.tracking.teams import TeamModel, fit_team_model
from pitch_eye.tracking.tracker import KitConfig, PlayerTracker, TrackerConfig


class Detector(Protocol):
    def detect(self, image: BGRImage) -> Detections: ...


ProgressFn = Callable[[int, int], None]  # (frames done, raw detections in the last frame)


def detect_video(
    video: Path,
    calibration: Calibration,
    detector: Detector,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    stride: int = 1,
    mask_margin_m: float = 1.5,
    progress: ProgressFn | None = None,
) -> DetectionCache:
    """Detect people on every frame and keep those whose feet are on the pitch (+ margin).

    Dropping spectators and people on adjacent pitches here keeps them out of tracking.
    """
    info = probe(video)
    model = calibration.model
    if (info.width, info.height) != (model.image_width, model.image_height):
        raise ValueError(
            f"Video is {info.width}x{info.height} but calibration is "
            f"{model.image_width}x{model.image_height}: recalibrate for this camera setup"
        )
    mask = pitch_mask(model, calibration.template, margin_m=mask_margin_m)
    builder = DetectionCacheBuilder(str(video), info.fps / stride)
    for n, frame in enumerate(iter_frames(video, stride=stride, start_s=start_s, end_s=end_s), 1):
        raw = detector.detect(frame.image)
        on_pitch = raw[points_in_mask(raw.foot_points, mask)]
        builder.add(
            frame.index, frame.timestamp_s, on_pitch, torso_colors(frame.image, on_pitch.xyxy)
        )
        if progress is not None:
            progress(n, len(raw))
    return builder.build()


def team_model_from_detections(
    cache: DetectionCache, *, min_conf: float = 0.5, max_samples: int = 50_000, seed: int = 0
) -> TeamModel:
    """Bib colors from confident detections with a clearly colored torso."""
    sat = np.nan_to_num(cache.torso[:, 0], nan=0.0)
    ab = cache.torso[:, 1:]
    ok = (sat >= MIN_TORSO_SATURATION) & (cache.confidence >= min_conf) & ~np.isnan(ab).any(axis=1)
    samples = ab[ok]
    if len(samples) > max_samples:
        samples = samples[
            np.random.default_rng(seed).choice(len(samples), max_samples, replace=False)
        ]
    return fit_team_model(samples, seed=seed)


@dataclass(frozen=True, slots=True)
class TrackedFrame:
    index: int  # video frame index
    time_s: float
    tracks: Detections
    pitch_xy: FloatArray  # (N, 2) meters, NaN where the foot point cannot be mapped
    torso: FloatArray  # (N, 3) torso color features, see tracking.colors


def track_detections(
    cache: DetectionCache,
    calibration: Calibration,
    team_model: TeamModel | None,
    *,
    tracker_config: TrackerConfig | None = None,
    kit_config: KitConfig | None = None,
) -> Iterator[TrackedFrame]:
    """Track cached detections; with a TeamModel, tracks never jump between kits."""
    tracker = PlayerTracker(cache.fps, tracker_config, team_model, kit_config)
    for index, time_s, dets, torso in cache.iter_frames():
        tracked = tracker.update(dets, torso)
        tracks = tracked.tracks
        pitch_xy = (
            calibration.model.image_to_pitch(tracks.foot_points)
            if len(tracks)
            else np.empty((0, 2))
        )
        yield TrackedFrame(index, time_s, tracks, pitch_xy, torso[tracked.det_index])


CSV_COLUMNS = (
    "frame",
    "time_s",
    "track_id",
    "class_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "foot_x_px",
    "foot_y_px",
    "x_m",
    "y_m",
    *TORSO_FEATURES,
)


class TracksCsvWriter:
    """Stream tracked frames to CSV (one row per tracked object per frame)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_COLUMNS)

    def write(self, ft: TrackedFrame) -> None:
        t = ft.tracks
        feet = t.foot_points
        for i in range(len(t)):
            x_m, y_m = ft.pitch_xy[i]
            self._writer.writerow(
                [
                    ft.index,
                    f"{ft.time_s:.3f}",
                    int(t.track_id[i]),
                    int(t.class_id[i]),
                    f"{t.confidence[i]:.3f}",
                    *(f"{v:.1f}" for v in t.xyxy[i]),
                    f"{feet[i, 0]:.1f}",
                    f"{feet[i, 1]:.1f}",
                    "" if np.isnan(x_m) else f"{x_m:.2f}",
                    "" if np.isnan(y_m) else f"{y_m:.2f}",
                    *("" if np.isnan(v) else f"{v:.2f}" for v in ft.torso[i]),
                ]
            )

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> TracksCsvWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
