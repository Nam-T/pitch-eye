"""Top-down pitch pictures for the analysis: heatmaps and average positions."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from pitch_eye.analytics.heatmap import Heatmap
from pitch_eye.analytics.shape import AveragePosition
from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.ingest.video import BGRImage
from pitch_eye.viz.annotate import Color

_GRASS = (40, 110, 40)
_LINE = (235, 235, 235)


class PitchCanvas:
    """Pitch seen from above, far sideline at the top (as the camera sees it)."""

    def __init__(self, template: PitchTemplate, px_per_m: float = 16.0, margin_m: float = 2.0):
        self.template, self.px_per_m, self.margin_m = template, px_per_m, margin_m
        self.width = round((template.length_m + 2 * margin_m) * px_per_m)
        self.height = round((template.width_m + 2 * margin_m) * px_per_m)

    def to_px(self, x: float, y: float) -> tuple[int, int]:
        return (
            round((x + self.margin_m) * self.px_per_m),
            round((self.template.width_m + self.margin_m - y) * self.px_per_m),
        )

    def blank(self) -> BGRImage:
        return np.full((self.height, self.width, 3), _GRASS, dtype=np.uint8)

    def draw_lines(self, image: BGRImage) -> BGRImage:
        for p, q in self.template.lines().values():
            cv2.line(image, self.to_px(*p), self.to_px(*q), _LINE, 2, cv2.LINE_AA)
        return image


def draw_heatmap(heat: Heatmap, title: str, *, px_per_m: float = 16.0) -> BGRImage:
    canvas = PitchCanvas(heat.template, px_per_m)
    image = canvas.blank()
    if heat.seconds.max() > 0:
        norm = np.clip(heat.seconds / np.quantile(heat.seconds[heat.seconds > 0], 0.99), 0, 1)
        # Rows of `seconds` run from the near line (y = 0) up; the image runs top-down.
        norm = norm[::-1]
        size = (
            round(heat.template.length_m * px_per_m),
            round(heat.template.width_m * px_per_m),
        )
        norm = np.asarray(
            cv2.resize(norm.astype(np.float32), size, interpolation=cv2.INTER_LINEAR),
            dtype=np.float64,
        )
        colors = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        alpha = np.clip(norm * 1.5, 0, 0.85)[..., None]
        x0, y0 = canvas.to_px(0, heat.template.width_m)
        area = image[y0 : y0 + size[1], x0 : x0 + size[0]].astype(np.float32)
        blended = area * (1 - alpha) + colors.astype(np.float32) * alpha
        image[y0 : y0 + size[1], x0 : x0 + size[0]] = blended.astype(np.uint8)
    canvas.draw_lines(image)
    _title(image, title)
    return image


def draw_average_positions(
    positions: Sequence[AveragePosition],
    template: PitchTemplate,
    colors: dict[int, Color],
    title: str,
    *,
    px_per_m: float = 16.0,
) -> BGRImage:
    """One dot per player at their average position, labelled with id and roaming radius."""
    canvas = PitchCanvas(template, px_per_m)
    image = canvas.draw_lines(canvas.blank())
    for pos in positions:
        color = colors.get(pos.team, (255, 255, 255))
        center = canvas.to_px(pos.x_m, pos.y_m)
        cv2.circle(image, center, round(0.6 * px_per_m), color, -1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{pos.player} ({pos.spread_m:.0f}m)",
            (center[0] + 12, center[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    _title(image, title)
    return image


def _title(image: BGRImage, text: str) -> None:
    cv2.putText(
        image, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
    )
