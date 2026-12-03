"""Appearance descriptors to re-identify a player after they disappear.

Teammates wear the same bib, so the bib itself cannot tell them apart. What differs is
everything else: the shirt under the bib (visible on the sleeves), shorts, socks and
shoes. Descriptors are color histograms of those body parts, with grass pixels removed.

Measured on a real match (same player at the start vs end of a long track, against
teammates on the pitch at the same time): ROC AUC 0.935 with CLAHE on lightness and only
the sharpest crops pooled. The pitch's mowing stripes make grass useless as a lighting
reference, and YOLO's own features barely separate players (AUC ~0.65).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from pitch_eye.detection.detections import BoolArray, FloatArray, IntArray
from pitch_eye.ingest.video import BGRImage, VideoOpenError
from pitch_eye.tracking.table import TrackTable

# Body-part regions as fractions of the person box: (top, bottom, left, right).
# The bib covers the central torso; sleeves show the shirt underneath.
BODY_PARTS: dict[str, tuple[float, float, float, float]] = {
    "sleeves": (0.15, 0.45, 0.0, 1.0),  # torso band; the bib's center is masked out below
    "shorts": (0.48, 0.68, 0.15, 0.85),
    "legs": (0.68, 0.88, 0.1, 0.9),  # socks / shins
    "shoes": (0.88, 1.0, 0.0, 1.0),
}
_BIB_CENTER = (0.3, 0.7)  # horizontal span of the sleeves band covered by the bib

# Coarse Lab histogram per part (L x a x b bins).
_BINS = (4, 4, 4)
_RANGES = [0, 256, 0, 256, 0, 256]
_MIN_PIXELS = 25
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def _non_grass_mask(crop: BGRImage) -> NDArray[np.uint8]:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    grass = (h >= 30) & (h <= 90) & (s >= 50)
    return np.asarray(~grass, dtype=np.uint8) * 255


def describe(image: BGRImage, box: FloatArray) -> FloatArray | None:
    """Concatenated, per-part L1-normalized Lab histograms; None if the box is unusable."""
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    h_img, w_img = image.shape[:2]
    x1, x2 = max(0, x1), min(w_img, x2)
    y1, y2 = max(0, y1), min(h_img, y2)
    if x2 - x1 < 8 or y2 - y1 < 30:
        return None
    person = image[y1:y2, x1:x2]
    h, w = person.shape[:2]
    mask_all = _non_grass_mask(person)
    lab = cv2.cvtColor(person, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE.apply(np.ascontiguousarray(lab[..., 0]))  # flatten light / shade
    parts: list[FloatArray] = []
    for name, (top, bottom, left, right) in BODY_PARTS.items():
        r0, r1 = int(top * h), max(int(top * h) + 1, int(bottom * h))
        c0, c1 = int(left * w), max(int(left * w) + 1, int(right * w))
        mask = mask_all[r0:r1, c0:c1].copy()
        if name == "sleeves":
            b0, b1 = int(_BIB_CENTER[0] * w) - c0, int(_BIB_CENTER[1] * w) - c0
            mask[:, max(0, b0) : max(0, b1)] = 0
        hist = cv2.calcHist([lab[r0:r1, c0:c1]], [0, 1, 2], mask, list(_BINS), _RANGES).ravel()
        total = hist.sum()
        if total < _MIN_PIXELS:
            return None
        parts.append(hist.astype(np.float64) / total)
    return np.concatenate(parts)


def distance(a: FloatArray, b: FloatArray) -> float:
    """Mean Hellinger distance over body parts (0 = identical, 1 = disjoint)."""
    n_parts = len(BODY_PARTS)
    pa = np.sqrt(a.reshape(n_parts, -1))
    pb = np.sqrt(b.reshape(n_parts, -1))
    bc = np.clip((pa * pb).sum(axis=1), 0.0, 1.0)  # Bhattacharyya coefficient per part
    return float(np.mean(np.sqrt(1.0 - bc)))


def sharpness(image: BGRImage, box: FloatArray) -> float:
    """Variance of the Laplacian inside the box (low = motion blur)."""
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    crop = image[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pool(
    descriptors: list[FloatArray], sharpness_scores: list[float], keep: float = 0.7
) -> FloatArray:
    """Mean descriptor of the sharpest `keep` share of crops (blurred crops shift colors)."""
    if not descriptors or len(descriptors) != len(sharpness_scores):
        raise ValueError("Need one sharpness score per descriptor, and at least one of each")
    cutoff = np.quantile(np.asarray(sharpness_scores), 1.0 - keep)
    chosen = [d for d, s in zip(descriptors, sharpness_scores, strict=True) if s >= cutoff]
    return np.mean(chosen, axis=0)


def isolated(xyxy: FloatArray, pad: float = 0.1) -> NDArray[np.bool_]:
    """Boxes of one frame that touch no other box (after padding); others mix two people."""
    w = (xyxy[:, 2] - xyxy[:, 0]) * pad
    h = (xyxy[:, 3] - xyxy[:, 1]) * pad / 2
    b = xyxy + np.column_stack([-w, -h, w, h])
    ix = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
    iy = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
    touching = (ix > 0) & (iy > 0)
    np.fill_diagonal(touching, False)
    return np.asarray(~touching.any(axis=1))


@dataclass(frozen=True, slots=True)
class CropRequest:
    key: int  # caller's id (e.g. row index in the track table)
    frame: int
    box: FloatArray


def iter_requested_frames(
    video: Path, requests: Iterable[CropRequest]
) -> Iterator[tuple[BGRImage, list[CropRequest]]]:
    """Decode only the frames that are needed (sequential grab, retrieve on demand)."""
    by_frame: dict[int, list[CropRequest]] = {}
    for req in requests:
        by_frame.setdefault(req.frame, []).append(req)
    if not by_frame:
        return
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise VideoOpenError(f"Cannot open video: {video}")
        last = max(by_frame)
        index = min(by_frame)
        if index > 0 and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            index = 0  # cannot seek: read from the start
        while index <= last:
            if not cap.grab():
                break
            reqs = by_frame.get(index)
            if reqs is not None:
                ok, image = cap.retrieve()
                if ok:
                    yield np.asarray(image, dtype=np.uint8), reqs
            index += 1
    finally:
        cap.release()


@dataclass(frozen=True, slots=True)
class AppearanceConfig:
    frame_step: int = 5  # describe clear boxes every N frames (6 per second at 30 fps)
    min_crops: int = 6  # fewer usable crops: appearance unknown, never trusted
    min_box_height_px: float = 60.0
    min_conf: float = 0.5
    keep_sharpest: float = 0.7


def contact_rows(table: TrackTable, pad: float = 0.1) -> BoolArray:
    """Rows whose box touches another box in the same frame (two people mixed, or a swap)."""
    frame = table["frame"].astype(np.int64)
    xyxy = np.column_stack([table["x1"], table["y1"], table["x2"], table["y2"]])
    contact = np.zeros(len(table), dtype=bool)
    order = np.argsort(frame, kind="stable")
    bounds = np.flatnonzero(np.diff(frame[order])) + 1
    for idx in np.split(order, bounds):
        if len(idx) > 1:
            contact[idx] = ~isolated(xyxy[idx], pad)
    return contact


def usable_rows(table: TrackTable, cfg: AppearanceConfig) -> BoolArray:
    """Rows whose crop shows one person clearly: confident, large enough, not touching others."""
    height = table["y2"] - table["y1"]
    return np.asarray(
        ~contact_rows(table)
        & (table["confidence"] >= cfg.min_conf)
        & (height >= cfg.min_box_height_px)
    )


@dataclass(frozen=True, slots=True)
class RowSamples:
    """Appearance of sampled rows of a track table (row = index into that table)."""

    rows: IntArray  # sorted
    descriptors: FloatArray  # (n, D)
    sharpness: FloatArray  # (n,)

    def select(self, rows: IntArray) -> tuple[FloatArray, FloatArray]:
        """Descriptors and sharpness of the given rows that were sampled."""
        hit = np.isin(self.rows, rows)
        return self.descriptors[hit], self.sharpness[hit]


def sample_rows(video: Path, table: TrackTable, cfg: AppearanceConfig | None = None) -> RowSamples:
    """Describe every clear box on every `frame_step`-th frame, in one pass over the video."""
    cfg = cfg or AppearanceConfig()
    frame = table["frame"].astype(np.int64)
    xyxy = np.column_stack([table["x1"], table["y1"], table["x2"], table["y2"]])
    wanted = np.flatnonzero(usable_rows(table, cfg) & (frame % cfg.frame_step == 0))
    requests = [CropRequest(int(r), int(frame[r]), xyxy[r]) for r in wanted]
    rows: list[int] = []
    descs: list[FloatArray] = []
    sharp: list[float] = []
    for image, reqs in iter_requested_frames(video, requests):
        for req in reqs:
            desc = describe(image, req.box)
            if desc is not None:
                rows.append(req.key)
                descs.append(desc)
                sharp.append(sharpness(image, req.box))
    order = np.argsort(rows)
    n_dims = len(BODY_PARTS) * int(np.prod(_BINS))
    return RowSamples(
        rows=np.asarray(rows, dtype=np.int64)[order],
        descriptors=np.asarray(descs).reshape(-1, n_dims)[order],
        sharpness=np.asarray(sharp, dtype=np.float64)[order],
    )


def pool_rows(samples: RowSamples, rows: IntArray, cfg: AppearanceConfig) -> FloatArray | None:
    """Pooled appearance over the sampled rows among `rows`; None if too few."""
    descs, sharp = samples.select(rows)
    if len(descs) < cfg.min_crops:
        return None
    return pool(list(descs), sharp.tolist(), cfg.keep_sharpest)


def track_appearance(
    table: TrackTable, samples: RowSamples, cfg: AppearanceConfig | None = None
) -> dict[int, FloatArray]:
    """track_id -> pooled appearance, for tracks with enough clear sampled crops."""
    cfg = cfg or AppearanceConfig()
    ids = table["track_id"].astype(np.int64)
    out: dict[int, FloatArray] = {}
    for tid in np.unique(ids):
        pooled = pool_rows(samples, np.flatnonzero(ids == tid), cfg)
        if pooled is not None:
            out[int(tid)] = pooled
    return out
