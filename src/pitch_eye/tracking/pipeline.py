"""Video -> detections -> pitch filter -> tracks -> pitch coordinates (meters)."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from pitch_eye.calibration import Calibration, pitch_mask
from pitch_eye.detection.detections import Detections, FloatArray, points_in_mask
from pitch_eye.ingest import Frame, iter_frames, probe
from pitch_eye.ingest.video import BGRImage
from pitch_eye.tracking.colors import TORSO_FEATURES, torso_colors
from pitch_eye.tracking.tracker import PlayerTracker, TrackerConfig


class Detector(Protocol):
    def detect(self, image: BGRImage) -> Detections: ...


@dataclass(frozen=True, slots=True)
class FrameTracks:
    frame: Frame
    tracks: Detections
    pitch_xy: FloatArray  # (N, 2) meters, NaN where the foot point cannot be mapped
    torso: FloatArray  # (N, 3) torso color features, see tracking.colors
    n_raw_detections: int


def track_video(
    video: Path,
    calibration: Calibration,
    detector: Detector,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    stride: int = 1,
    mask_margin_m: float = 1.5,
    tracker_config: TrackerConfig | None = None,
) -> Iterator[FrameTracks]:
    """Detect and track players frame by frame, keeping only people on the pitch.

    A detection is kept when its foot point lies inside the pitch (+ margin), which
    drops spectators and people on adjacent pitches before they get track IDs.
    """
    info = probe(video)
    model = calibration.model
    if (info.width, info.height) != (model.image_width, model.image_height):
        raise ValueError(
            f"Video is {info.width}x{info.height} but calibration is "
            f"{model.image_width}x{model.image_height}: recalibrate for this camera setup"
        )
    mask = pitch_mask(model, calibration.template, margin_m=mask_margin_m)
    tracker = PlayerTracker(info.fps / stride, tracker_config)

    for frame in iter_frames(video, stride=stride, start_s=start_s, end_s=end_s):
        raw = detector.detect(frame.image)
        on_pitch = raw[points_in_mask(raw.foot_points, mask)]
        tracks = tracker.update(on_pitch)
        pitch_xy = model.image_to_pitch(tracks.foot_points) if len(tracks) else np.empty((0, 2))
        yield FrameTracks(
            frame=frame,
            tracks=tracks,
            pitch_xy=pitch_xy,
            torso=torso_colors(frame.image, tracks.xyxy),
            n_raw_detections=len(raw),
        )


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
    """Stream FrameTracks rows to CSV (one row per tracked object per frame)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_COLUMNS)

    def write(self, ft: FrameTracks) -> None:
        t = ft.tracks
        feet = t.foot_points
        for i in range(len(t)):
            x_m, y_m = ft.pitch_xy[i]
            self._writer.writerow(
                [
                    ft.frame.index,
                    f"{ft.frame.timestamp_s:.3f}",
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
