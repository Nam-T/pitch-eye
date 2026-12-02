"""Detection container shared by detection, tracking and analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

# COCO class ids used by pretrained YOLO models.
PERSON_CLASS = 0
BALL_CLASS = 32


@dataclass(frozen=True, slots=True)
class Detections:
    """N boxes in image pixels. `track_id` is -1 until a tracker assigns one."""

    xyxy: FloatArray  # (N, 4)
    confidence: FloatArray  # (N,)
    class_id: IntArray  # (N,)
    track_id: IntArray  # (N,)

    def __post_init__(self) -> None:
        n = len(self.xyxy)
        if self.xyxy.shape != (n, 4):
            raise ValueError(f"xyxy must have shape (N, 4), got {self.xyxy.shape}")
        for name in ("confidence", "class_id", "track_id"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")

    @classmethod
    def create(
        cls,
        xyxy: FloatArray,
        confidence: FloatArray,
        class_id: IntArray,
        track_id: IntArray | None = None,
    ) -> Detections:
        xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        n = len(xyxy)
        return cls(
            xyxy=xyxy,
            confidence=np.asarray(confidence, dtype=np.float64).reshape(n),
            class_id=np.asarray(class_id, dtype=np.int64).reshape(n),
            track_id=(
                np.full(n, -1, dtype=np.int64)
                if track_id is None
                else np.asarray(track_id, dtype=np.int64).reshape(n)
            ),
        )

    @classmethod
    def empty(cls) -> Detections:
        return cls.create(np.empty((0, 4)), np.empty(0), np.empty(0, dtype=np.int64))

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, mask: BoolArray | IntArray) -> Detections:
        return Detections(
            xyxy=self.xyxy[mask],
            confidence=self.confidence[mask],
            class_id=self.class_id[mask],
            track_id=self.track_id[mask],
        )

    @property
    def foot_points(self) -> FloatArray:
        """Bottom-center of each box: where the player touches the pitch."""
        x1, _, x2, y2 = self.xyxy.T
        points: FloatArray = np.column_stack([(x1 + x2) / 2.0, y2])
        return points


def points_in_mask(points: FloatArray, mask: NDArray[np.uint8]) -> BoolArray:
    """True for points (x, y pixels) that fall on a non-zero mask pixel."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    h, w = mask.shape[:2]
    xs = np.round(points[:, 0]).astype(np.int64)
    ys = np.round(points[:, 1]).astype(np.int64)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    result = np.zeros(len(points), dtype=bool)
    result[inside] = mask[ys[inside], xs[inside]] > 0
    return result
