"""Detections of a whole video, saved once so tracking can be re-run without YOLO.

YOLO is the slow step (~8.5 fps on an M4 Pro); tracking is fast. Keeping every on-pitch
detection with its torso color lets the tracker be tuned and re-run in seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pitch_eye.detection.detections import Detections, FloatArray, IntArray

FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class DetectionCache:
    """One row per detection. Frames with no detection appear only in `frame_times`."""

    video: str
    fps: float  # frames per second of the cached sequence (video fps / stride)
    frame_index: IntArray  # (F,) video frame index of every processed frame
    frame_time_s: FloatArray  # (F,)
    frame: IntArray  # (N,) video frame index of each detection
    xyxy: FloatArray  # (N, 4)
    confidence: FloatArray  # (N,)
    torso: FloatArray  # (N, 3) see tracking.colors.TORSO_FEATURES

    def __post_init__(self) -> None:
        n = len(self.frame)
        if not (len(self.xyxy) == len(self.confidence) == len(self.torso) == n):
            raise ValueError("Detection columns have different lengths")
        if len(self.frame_index) != len(self.frame_time_s):
            raise ValueError("frame_index and frame_time_s have different lengths")

    def __len__(self) -> int:
        return len(self.frame)

    def iter_frames(self) -> Iterator[tuple[int, float, Detections, FloatArray]]:
        """(frame index, time, detections, torso) for every processed frame, in order."""
        order = np.argsort(self.frame, kind="stable")
        frames = self.frame[order]
        starts = np.searchsorted(frames, self.frame_index, side="left")
        ends = np.searchsorted(frames, self.frame_index, side="right")
        for f, t, a, b in zip(self.frame_index, self.frame_time_s, starts, ends, strict=True):
            rows = order[a:b]
            dets = Detections.create(
                self.xyxy[rows], self.confidence[rows], np.zeros(len(rows), dtype=np.int64)
            )
            yield int(f), float(t), dets, self.torso[rows]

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
            torso=self.torso.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> DetectionCache:
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(
                    f"{path}: detection cache format {version}, expected {FORMAT_VERSION}"
                )
            return cls(
                video=str(data["video"]),
                fps=float(data["fps"]),
                frame_index=data["frame_index"].astype(np.int64),
                frame_time_s=data["frame_time_s"].astype(np.float64),
                frame=data["frame"].astype(np.int64),
                xyxy=data["xyxy"].astype(np.float64),
                confidence=data["confidence"].astype(np.float64),
                torso=data["torso"].astype(np.float64),
            )


class DetectionCacheBuilder:
    """Collect detections frame by frame, then build a DetectionCache."""

    def __init__(self, video: str, fps: float) -> None:
        self._video, self._fps = video, fps
        self._frame_index: list[int] = []
        self._frame_time: list[float] = []
        self._frame: list[IntArray] = []
        self._xyxy: list[FloatArray] = []
        self._conf: list[FloatArray] = []
        self._torso: list[FloatArray] = []

    def add(self, frame_index: int, time_s: float, dets: Detections, torso: FloatArray) -> None:
        self._frame_index.append(frame_index)
        self._frame_time.append(time_s)
        self._frame.append(np.full(len(dets), frame_index, dtype=np.int64))
        self._xyxy.append(dets.xyxy)
        self._conf.append(dets.confidence)
        self._torso.append(torso.reshape(-1, 3))

    def build(self) -> DetectionCache:
        def cat(parts: list[np.ndarray], shape: tuple[int, ...], dtype: type) -> np.ndarray:
            return np.concatenate(parts) if parts else np.empty(shape, dtype=dtype)

        return DetectionCache(
            video=self._video,
            fps=self._fps,
            frame_index=np.asarray(self._frame_index, dtype=np.int64),
            frame_time_s=np.asarray(self._frame_time, dtype=np.float64),
            frame=cat(self._frame, (0,), np.int64),
            xyxy=cat(self._xyxy, (0, 4), np.float64),
            confidence=cat(self._conf, (0,), np.float64),
            torso=cat(self._torso, (0, 3), np.float64),
        )
