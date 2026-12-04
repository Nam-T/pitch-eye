"""Ball candidates: every box YOLO calls a sports ball on (or just off) the pitch.

The ball is 22cm: ~10-30px wide in a 4K frame, a few pixels on the far side. YOLO finds
it often but also calls shoes, heads and still objects at the line a ball, so nothing is
decided here: every candidate down to a low confidence is kept, and the ball's path is
chosen later from how candidates move from frame to frame (`tracking.ball`). This pass is
separate from the person pass (`detect`): it can be run on videos detected before.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from pitch_eye.calibration import Calibration, pitch_mask
from pitch_eye.detection.detections import Detections, FloatArray, IntArray, points_in_mask
from pitch_eye.ingest import iter_frames, probe
from pitch_eye.ingest.video import BGRImage

FORMAT_VERSION = 1


class Detector(Protocol):
    def detect(self, image: BGRImage) -> Detections: ...


@dataclass(frozen=True, slots=True)
class BallCandidates:
    """One row per candidate box. Frames with none appear only in `frame_index`."""

    video: str
    fps: float  # of the processed sequence (video fps / stride)
    frame_index: IntArray  # (F,) every processed video frame
    frame_time_s: FloatArray  # (F,)
    frame: IntArray  # (N,) video frame of each candidate
    xyxy: FloatArray  # (N, 4) pixels
    confidence: FloatArray  # (N,)

    def __post_init__(self) -> None:
        if not (len(self.frame) == len(self.xyxy) == len(self.confidence)):
            raise ValueError("Ball candidate columns have different lengths")
        if len(self.frame_index) != len(self.frame_time_s):
            raise ValueError("frame_index and frame_time_s have different lengths")

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def centers(self) -> FloatArray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.column_stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            format_version=np.array(FORMAT_VERSION),
            video=np.array(self.video),
            fps=np.array(self.fps),
            frame_index=self.frame_index,
            frame_time_s=self.frame_time_s,
            frame=self.frame,
            xyxy=self.xyxy.astype(np.float32),
            confidence=self.confidence.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> BallCandidates:
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(f"{path}: ball file format {version}, expected {FORMAT_VERSION}")
            return cls(
                video=str(data["video"]),
                fps=float(data["fps"]),
                frame_index=data["frame_index"].astype(np.int64),
                frame_time_s=data["frame_time_s"].astype(np.float64),
                frame=data["frame"].astype(np.int64),
                xyxy=data["xyxy"].astype(np.float64).reshape(-1, 4),
                confidence=data["confidence"].astype(np.float64),
            )


def detect_balls(
    video: Path,
    calibration: Calibration,
    detector: Detector,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    stride: int = 1,
    mask_margin_m: float = 3.0,
    progress: Callable[[int, int], None] | None = None,
) -> BallCandidates:
    """Ball candidates whose centre is on the pitch, with a margin wider than for players:
    a shot or a cross leaves the lines before it is over."""
    info = probe(video)
    model = calibration.model
    if (info.width, info.height) != (model.image_width, model.image_height):
        raise ValueError(
            f"Video is {info.width}x{info.height} but calibration is "
            f"{model.image_width}x{model.image_height}: recalibrate for this camera setup"
        )
    mask = pitch_mask(model, calibration.template, margin_m=mask_margin_m)
    index: list[int] = []
    times: list[float] = []
    frames: list[IntArray] = []
    boxes: list[FloatArray] = []
    confs: list[FloatArray] = []
    for n, frame in enumerate(iter_frames(video, stride=stride, start_s=start_s, end_s=end_s), 1):
        raw = detector.detect(frame.image)
        x1, y1, x2, y2 = raw.xyxy.T if len(raw) else (np.empty(0),) * 4
        keep = points_in_mask(np.column_stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0]), mask)
        index.append(frame.index)
        times.append(frame.timestamp_s)
        frames.append(np.full(int(keep.sum()), frame.index, dtype=np.int64))
        boxes.append(raw.xyxy[keep].reshape(-1, 4))
        confs.append(raw.confidence[keep])
        if progress is not None:
            progress(n, int(keep.sum()))
    return BallCandidates(
        video=str(video),
        fps=info.fps / stride,
        frame_index=np.asarray(index, dtype=np.int64),
        frame_time_s=np.asarray(times, dtype=np.float64),
        frame=np.concatenate(frames) if frames else np.empty(0, dtype=np.int64),
        xyxy=np.concatenate(boxes) if boxes else np.empty((0, 4)),
        confidence=np.concatenate(confs) if confs else np.empty(0),
    )
