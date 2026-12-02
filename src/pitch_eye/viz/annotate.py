"""Draw tracks on frames and a top-down pitch radar (minimap)."""

from __future__ import annotations

import cv2
import numpy as np

from pitch_eye.calibration import PitchTemplate
from pitch_eye.detection.detections import Detections, FloatArray
from pitch_eye.ingest.video import BGRImage

_PITCH_GREEN = (40, 110, 40)
_LINE_WHITE = (235, 235, 235)


def track_color(track_id: int) -> tuple[int, int, int]:
    """Stable, distinct-ish BGR color per track id (golden-ratio hue spacing)."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 179)
    hsv = np.array([[[hue, 200, 255]]], dtype=np.uint8)
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw_tracks(image: BGRImage, tracks: Detections) -> BGRImage:
    out = image.copy()
    thickness = max(2, image.shape[1] // 1000)
    font_scale = image.shape[1] / 2400
    for (x1, y1, x2, y2), tid in zip(tracks.xyxy, tracks.track_id, strict=True):
        color = track_color(int(tid))
        cv2.rectangle(out, (round(x1), round(y1)), (round(x2), round(y2)), color, thickness)
        cx = round((x1 + x2) / 2)
        cv2.ellipse(
            out,
            (cx, round(y2)),
            (round((x2 - x1) * 0.6), round((x2 - x1) * 0.2)),
            0,
            0,
            360,
            color,
            thickness,
        )
        cv2.putText(
            out,
            str(int(tid)),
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
    pitch_xy: FloatArray,
    track_ids: FloatArray | np.ndarray,
    *,
    px_per_m: float = 10.0,
    margin_m: float = 2.0,
) -> BGRImage:
    """Top-down pitch with one dot per track (far sideline at the top, like the camera)."""
    w = round((template.length_m + 2 * margin_m) * px_per_m)
    h = round((template.width_m + 2 * margin_m) * px_per_m)
    radar = np.full((h, w, 3), _PITCH_GREEN, dtype=np.uint8)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return round((x + margin_m) * px_per_m), round((template.width_m + margin_m - y) * px_per_m)

    for p, q in template.lines().values():
        cv2.line(radar, to_px(*p), to_px(*q), _LINE_WHITE, 1, cv2.LINE_AA)
    for (x, y), tid in zip(pitch_xy, track_ids, strict=True):
        if np.isnan(x) or np.isnan(y):
            continue
        center = to_px(float(x), float(y))
        cv2.circle(radar, center, max(3, round(px_per_m * 0.5)), track_color(int(tid)), -1)
        cv2.putText(
            radar,
            str(int(tid)),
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
    tracks: Detections,
    template: PitchTemplate,
    pitch_xy: FloatArray,
    *,
    out_width: int = 1920,
) -> BGRImage:
    """Annotated frame, downscaled to `out_width`, with the radar in the top-left corner.

    Top-left is sky in this camera setup; the top-right shows the far right goal area.
    """
    annotated = draw_tracks(image, tracks)
    scale = out_width / image.shape[1]
    small = np.asarray(
        cv2.resize(
            annotated, (out_width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA
        ),
        dtype=np.uint8,
    )
    radar = draw_radar(template, pitch_xy, tracks.track_id, px_per_m=out_width / 200)
    rh, rw = radar.shape[:2]
    small[8 : 8 + rh, 8 : 8 + rw] = radar
    return small
