"""Read GoPro (or any OpenCV-readable) video files."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

BGRImage = NDArray[np.uint8]


class VideoOpenError(RuntimeError):
    """Raised when a video file cannot be opened or decoded."""


@dataclass(frozen=True, slots=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    timestamp_s: float
    image: BGRImage


@contextmanager
def _open(path: Path) -> Iterator[cv2.VideoCapture]:
    if not path.is_file():
        raise VideoOpenError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoOpenError(f"Cannot open video (unsupported codec?): {path}")
        yield cap
    finally:
        cap.release()


def probe(path: Path) -> VideoInfo:
    """Read basic metadata without decoding the whole file."""
    with _open(path) as cap:
        return VideoInfo(
            path=path,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )


def iter_frames(
    path: Path,
    *,
    stride: int = 1,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[Frame]:
    """Yield every `stride`-th frame in [start_s, end_s).

    Frames are decoded sequentially (grab without retrieve for skipped frames),
    which is faster and more reliable than seeking on long GoPro H.265 files.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if start_s < 0 or (end_s is not None and end_s <= start_s):
        raise ValueError(f"Invalid time range: start_s={start_s}, end_s={end_s}")

    with _open(path) as cap:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise VideoOpenError(f"Video reports invalid FPS ({fps}): {path}")

        start_idx = round(start_s * fps)
        end_idx = round(end_s * fps) if end_s is not None else None
        if start_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

        index = start_idx
        while end_idx is None or index < end_idx:
            if (index - start_idx) % stride == 0:
                ok, image = cap.read()
                if not ok:
                    break
                yield Frame(
                    index=index,
                    timestamp_s=index / fps,
                    image=np.asarray(image, dtype=np.uint8),
                )
            elif not cap.grab():
                break
            index += 1


def extract_frames(
    path: Path,
    out_dir: Path,
    *,
    every_s: float = 1.0,
    start_s: float = 0.0,
    end_s: float | None = None,
    image_ext: str = "jpg",
) -> list[Path]:
    """Save one frame every `every_s` seconds as images; return written paths."""
    if every_s <= 0:
        raise ValueError(f"every_s must be > 0, got {every_s}")

    info = probe(path)
    stride = max(1, round(every_s * info.fps))
    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for frame in iter_frames(path, stride=stride, start_s=start_s, end_s=end_s):
        target = out_dir / f"{path.stem}_f{frame.index:07d}.{image_ext}"
        if not cv2.imwrite(str(target), frame.image):
            raise OSError(f"Failed to write frame image: {target}")
        written.append(target)
    return written
