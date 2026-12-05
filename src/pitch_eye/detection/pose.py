"""Skeletons (YOLO-pose, 17 COCO keypoints) of the players near the ball.

Who touched the ball is decided in the image, at the feet: a ball's position on the
pitch is the bottom of its box, which puts a ball in the air far behind the player under
it, and a ball rolling past a player within a metre is no touch. The ankles say both.

Pose runs on each tracked player within `near_m` of the ball (or of where it was last
seen), cropped with a margin, not on the whole 4K frame: a far player is 40-60px tall,
too small for a pose model at a whole-frame size. On sample 20261117 (fourth chapter,
an M4 Pro, `imgsz` 320) this took ~7 minutes for a 9-minute chapter.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pitch_eye.detection.detections import FloatArray, IntArray
from pitch_eye.ingest.video import BGRImage, Frame
from pitch_eye.tracking.table import TrackTable

FORMAT_VERSION = 1
N_KEYPOINTS = 17
WRISTS = (9, 10)
HIPS = (11, 12)
ANKLES = (15, 16)


@dataclass(frozen=True, slots=True)
class Skeletons:
    """Skeletons found in crops: boxes (M, 4), keypoints (M, 17, 2), confidence (M, 17),
    all in crop pixels."""

    xyxy: FloatArray
    keypoints: FloatArray
    confidence: FloatArray


class PoseEstimator(Protocol):
    def estimate(self, crops: Sequence[BGRImage]) -> list[Skeletons]: ...


@dataclass(frozen=True, slots=True)
class PoseConfig:
    near_m: float = 5.0  # players this close to the ball get a skeleton
    pad: float = 0.35  # crop margin, as a share of the box width (half of it vertically)


@dataclass(frozen=True, slots=True)
class Poses:
    """One skeleton per (frame, player): image pixels; `box` is the player's track box."""

    video: str
    fps: float
    frame: IntArray  # (N,)
    player: IntArray  # (N,) player_track
    box: FloatArray  # (N, 4)
    keypoints: FloatArray  # (N, 17, 2)
    confidence: FloatArray  # (N, 17)

    def __post_init__(self) -> None:
        n = len(self.frame)
        if not (len(self.player) == len(self.box) == len(self.keypoints) == n):
            raise ValueError("Pose columns have different lengths")
        if len(self.confidence) != n:
            raise ValueError("Pose columns have different lengths")

    def __len__(self) -> int:
        return len(self.frame)

    def by_frame(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i, f in enumerate(self.frame.tolist()):
            out.setdefault(int(f), []).append(i)
        return out

    def nearest(self, row: int, point: FloatArray, joints: Sequence[int], min_conf: float) -> float:
        """Distance from `point` to the nearest of `joints` seen with `min_conf`, in body
        heights (the track box's height); inf if none was seen."""
        height = float(self.box[row, 3] - self.box[row, 1])
        seen = [j for j in joints if self.confidence[row, j] > min_conf]
        if not seen or height <= 0:
            return float("inf")
        d = np.linalg.norm(self.keypoints[row, seen] - point, axis=1)
        return float(d.min()) / height

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            format_version=np.array(FORMAT_VERSION),
            video=np.array(self.video),
            fps=np.array(self.fps),
            frame=self.frame,
            player=self.player,
            box=self.box.astype(np.float32),
            keypoints=self.keypoints.astype(np.float32),
            confidence=self.confidence.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path) -> Poses:
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != FORMAT_VERSION:
                raise ValueError(f"{path}: pose file format {version}, expected {FORMAT_VERSION}")
            return cls(
                video=str(data["video"]),
                fps=float(data["fps"]),
                frame=data["frame"].astype(np.int64),
                player=data["player"].astype(np.int64),
                box=data["box"].astype(np.float64).reshape(-1, 4),
                keypoints=data["keypoints"].astype(np.float64).reshape(-1, N_KEYPOINTS, 2),
                confidence=data["confidence"].astype(np.float64).reshape(-1, N_KEYPOINTS),
            )


class YoloPose:
    """Ultralytics YOLO-pose on batches of crops."""

    def __init__(
        self, weights: Path, *, device: str | None = None, imgsz: int = 320, conf: float = 0.2
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO pose weights not found: {weights}")
        from ultralytics.models import YOLO

        from pitch_eye.detection.detector import default_device

        self._model = YOLO(str(weights))
        self.device = device or default_device()
        self.imgsz = imgsz
        self.conf = conf

    def estimate(self, crops: Sequence[BGRImage]) -> list[Skeletons]:
        results: list[Any] = list(
            self._model.predict(
                list(crops), imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
            )
        )
        out: list[Skeletons] = []
        for r in results:
            if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
                out.append(
                    Skeletons(
                        np.empty((0, 4)),
                        np.empty((0, N_KEYPOINTS, 2)),
                        np.empty((0, N_KEYPOINTS)),
                    )
                )
                continue
            out.append(
                Skeletons(
                    np.asarray(r.boxes.xyxy.cpu().numpy(), dtype=np.float64),
                    np.asarray(r.keypoints.xy.cpu().numpy(), dtype=np.float64),
                    np.asarray(r.keypoints.conf.cpu().numpy(), dtype=np.float64),
                )
            )
        return out


def _overlap(boxes: FloatArray, box: FloatArray) -> FloatArray:
    w = np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0])
    h = np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1])
    out: FloatArray = np.maximum(w, 0.0) * np.maximum(h, 0.0)
    return out


def poses_near_ball(
    frames: Iterable[Frame],
    tracks: TrackTable,
    ball: TrackTable,
    estimator: PoseEstimator,
    *,
    video: str = "",
    fps: float = 30.0,
    cfg: PoseConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Poses:
    """A skeleton for each measured track box within `near_m` of the ball (module doc).

    In each crop the skeleton whose box overlaps the track box most is the player's; a
    crop with none overlapping gives no skeleton."""
    cfg = cfg or PoseConfig()
    ball_at = {
        int(f): (float(x), float(y))
        for f, x, y in zip(ball["frame"], ball["x_m"], ball["y_m"], strict=True)
        if np.isfinite(x) and np.isfinite(y)
    }
    measured = (tracks["filled"] == 0) & np.isfinite(tracks["player_track"])
    measured &= np.isfinite(tracks["x1"])
    rows_at: dict[int, list[int]] = {}
    for i in np.flatnonzero(measured):
        rows_at.setdefault(int(tracks["frame"][i]), []).append(int(i))
    boxes_all = np.column_stack([tracks[c] for c in ("x1", "y1", "x2", "y2")])
    pxy = np.column_stack([tracks["x_m"], tracks["y_m"]])
    out_frame: list[int] = []
    out_player: list[int] = []
    out_box: list[FloatArray] = []
    out_kp: list[FloatArray] = []
    out_conf: list[FloatArray] = []
    last: tuple[float, float] | None = None

    def skeletons_in(frame: Frame) -> int:
        rows = rows_at.get(frame.index, [])
        if last is None or not rows:
            return 0
        near = [i for i in rows if np.hypot(*(pxy[i] - last)) <= cfg.near_m]
        if not near:
            return 0
        height, width = frame.image.shape[:2]
        crops: list[BGRImage] = []
        origins: list[tuple[int, int]] = []
        for i in near:
            x1, y1, x2, y2 = boxes_all[i]
            w, h = x2 - x1, y2 - y1
            a, b = int(max(x1 - cfg.pad * w, 0)), int(max(y1 - cfg.pad * h / 2, 0))
            c, d = int(min(x2 + cfg.pad * w, width)), int(min(y2 + cfg.pad * h / 2, height))
            crops.append(frame.image[b:d, a:c])
            origins.append((a, b))
        found = 0
        for i, (a, b), sk in zip(near, origins, estimator.estimate(crops), strict=True):
            if not len(sk.xyxy):
                continue
            overlap = _overlap(sk.xyxy + np.array([a, b, a, b], dtype=np.float64), boxes_all[i])
            j = int(np.argmax(overlap))
            if overlap[j] <= 0:
                continue
            out_frame.append(frame.index)
            out_player.append(int(tracks["player_track"][i]))
            out_box.append(boxes_all[i])
            out_kp.append(sk.keypoints[j] + np.array([a, b], dtype=np.float64))
            out_conf.append(sk.confidence[j])
            found += 1
        return found

    for n, frame in enumerate(frames, 1):
        last = ball_at.get(frame.index, last)
        found = skeletons_in(frame)
        if progress is not None:
            progress(n, found)
    return Poses(
        video=video,
        fps=fps,
        frame=np.asarray(out_frame, dtype=np.int64),
        player=np.asarray(out_player, dtype=np.int64),
        box=np.asarray(out_box, dtype=np.float64).reshape(-1, 4),
        keypoints=np.asarray(out_kp, dtype=np.float64).reshape(-1, N_KEYPOINTS, 2),
        confidence=np.asarray(out_conf, dtype=np.float64).reshape(-1, N_KEYPOINTS),
    )
