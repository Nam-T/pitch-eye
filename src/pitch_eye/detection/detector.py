"""YOLO person / ball detector (Ultralytics), running on Apple MPS when available."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pitch_eye.detection.detections import PERSON_CLASS, Detections
from pitch_eye.ingest.video import BGRImage

# Ultralytics silently pip-installs missing packages and downloads weights by default.
# Dependencies are managed by uv and weights are passed explicitly, so turn that off.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")


def default_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class PlayerDetector:
    """Detect people (and optionally the ball) in full-resolution frames.

    `imgsz` is the inference size of the longer side. Far players in a 4K overhead
    view are only ~40-60px tall, so inference needs to run well above YOLO's default 640.
    """

    def __init__(
        self,
        weights: Path,
        *,
        device: str | None = None,
        imgsz: int = 1920,
        conf: float = 0.1,
        classes: Sequence[int] = (PERSON_CLASS,),
        half: bool = False,
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        from ultralytics.models import YOLO

        self._model = YOLO(str(weights))
        self.device = device or default_device()
        self.imgsz = imgsz
        self.conf = conf
        self.classes = list(classes)
        self.half = half

    def detect(self, image: BGRImage) -> Detections:
        return self.detect_batch([image])[0]

    def detect_batch(self, images: Sequence[BGRImage]) -> list[Detections]:
        """Run YOLO on a batch of frames in a single forward pass."""
        if not images:
            return []
        results: list[Any] = list(
            self._model.predict(
                list(images),
                imgsz=self.imgsz,
                conf=self.conf,
                classes=self.classes,
                device=self.device,
                half=self.half,
                verbose=False,
            )
        )
        return [_to_detections(res) for res in results]


def _to_detections(result: Any) -> Detections:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return Detections.empty()
    boxes = boxes.cpu().numpy()
    return Detections.create(
        xyxy=np.asarray(boxes.xyxy, dtype=np.float64),
        confidence=np.asarray(boxes.conf, dtype=np.float64),
        class_id=np.asarray(boxes.cls, dtype=np.int64),
    )
