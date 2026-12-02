"""Draw tracked objects on frames and a top-down pitch radar (minimap)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pitch_eye.calibration import PitchTemplate
from pitch_eye.detection.detections import BoolArray, Detections, FloatArray
from pitch_eye.ingest.video import BGRImage

Color = tuple[int, int, int]

_PITCH_GREEN = (40, 110, 40)
_LINE_WHITE = (235, 235, 235)


@dataclass(frozen=True, slots=True)
class Marks:
    """What to draw for one frame: boxes (image px), pitch positions (m), labels, colors."""

    xyxy: FloatArray  # (N, 4)
    pitch_xy: FloatArray  # (N, 2), NaN = not on the radar
    labels: list[str]
    colors: list[Color]
    estimated: BoolArray | None = None  # position inferred, not detected: hollow dot, no box

    def __post_init__(self) -> None:
        n = len(self.xyxy)
        if not (len(self.pitch_xy) == len(self.labels) == len(self.colors) == n):
            raise ValueError("Marks fields must all have the same length")
        if self.estimated is not None and len(self.estimated) != n:
            raise ValueError("Marks fields must all have the same length")

    def is_estimated(self) -> BoolArray:
        if self.estimated is None:
            return np.zeros(len(self.xyxy), dtype=bool)
        return np.asarray(self.estimated, dtype=bool)


def track_color(track_id: int) -> Color:
    """Stable, distinct-ish BGR color per track id (golden-ratio hue spacing)."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 179)
    hsv = np.array([[[hue, 200, 255]]], dtype=np.uint8)
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def marks_from_tracks(tracks: Detections, pitch_xy: FloatArray) -> Marks:
    """Raw tracker output: label and color by track id."""
    ids = [int(t) for t in tracks.track_id]
    return Marks(tracks.xyxy, pitch_xy, [str(t) for t in ids], [track_color(t) for t in ids])


def draw_boxes(image: BGRImage, marks: Marks) -> BGRImage:
    out = image.copy()
    thickness = max(2, image.shape[1] // 1000)
    font_scale = image.shape[1] / 2400
    for (x1, y1, x2, y2), label, color, estimated in zip(
        marks.xyxy, marks.labels, marks.colors, marks.is_estimated(), strict=True
    ):
        if estimated or np.isnan([x1, y1, x2, y2]).any():
            continue
        cv2.rectangle(out, (round(x1), round(y1)), (round(x2), round(y2)), color, thickness)
        axes = (round((x2 - x1) * 0.6), round((x2 - x1) * 0.2))
        cv2.ellipse(out, (round((x1 + x2) / 2), round(y2)), axes, 0, 0, 360, color, thickness)
        cv2.putText(
            out,
            label,
            (round(x1), round(y1) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return out


def draw_radar(
    template: PitchTemplate,
    marks: Marks,
    *,
    px_per_m: float = 10.0,
    margin_m: float = 2.0,
) -> BGRImage:
    """Top-down pitch with one dot per object (far sideline at the top, like the camera)."""
    w = round((template.length_m + 2 * margin_m) * px_per_m)
    h = round((template.width_m + 2 * margin_m) * px_per_m)
    radar = np.full((h, w, 3), _PITCH_GREEN, dtype=np.uint8)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return round((x + margin_m) * px_per_m), round((template.width_m + margin_m - y) * px_per_m)

    for p, q in template.lines().values():
        cv2.line(radar, to_px(*p), to_px(*q), _LINE_WHITE, 1, cv2.LINE_AA)
    for (x, y), label, color, estimated in zip(
        marks.pitch_xy, marks.labels, marks.colors, marks.is_estimated(), strict=True
    ):
        if np.isnan(x) or np.isnan(y):
            continue
        center = to_px(float(x), float(y))
        radius = max(3, round(px_per_m * 0.5))
        cv2.circle(radar, center, radius, color, 1 if estimated else -1, cv2.LINE_AA)
        cv2.putText(
            radar,
            label,
            (center[0] + 5, center[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return radar


def compose_frame(
    image: BGRImage,
    template: PitchTemplate,
    marks: Marks,
    *,
    out_width: int = 1920,
) -> BGRImage:
    """Annotated frame, downscaled to `out_width`, with the radar in the top-left corner.

    Top-left is sky in this camera setup; the top-right shows the far right goal area.
    """
    annotated = draw_boxes(image, marks)
    size = (out_width, round(image.shape[0] * out_width / image.shape[1]))
    small = np.asarray(cv2.resize(annotated, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
    radar = draw_radar(template, marks, px_per_m=out_width / 200)
    rh, rw = radar.shape[:2]
    small[8 : 8 + rh, 8 : 8 + rw] = radar
    return small
