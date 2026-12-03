"""Visual checks for a calibration: pitch overlay, top-down view, pitch mask."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from pitch_eye.calibration.model import CameraModel, FloatArray
from pitch_eye.calibration.pitch import PitchTemplate

BGRImage = NDArray[np.uint8]

_LINE_COLOR = (0, 255, 255)
_GRID_COLOR = (255, 200, 0)
_POINT_COLOR = (0, 0, 255)


_MASK_STEP_PX = 4  # mask resolution: one pitch lookup per 4x4 pixel block
_MAX_DRAW_COORD = 1e5  # keep coordinates well inside int32 for OpenCV


def _drawable(pixels: FloatArray) -> NDArray[np.bool_]:
    ok: NDArray[np.bool_] = np.isfinite(pixels).all(axis=1) & (
        np.abs(pixels) < _MAX_DRAW_COORD
    ).all(axis=1)
    return ok


def _draw_world_polyline(
    image: BGRImage,
    model: CameraModel,
    world: FloatArray,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    pixels = model.pitch_to_image(world)
    valid = _drawable(pixels)
    # Draw each contiguous run of valid points separately.
    run: list[FloatArray] = []
    for ok, px in zip(valid, pixels, strict=True):
        if ok:
            run.append(px)
        elif run:
            _polyline(image, run, color, thickness)
            run = []
    if run:
        _polyline(image, run, color, thickness)


def _polyline(
    image: BGRImage, pts: list[FloatArray], color: tuple[int, int, int], thickness: int
) -> None:
    if len(pts) < 2:
        return
    arr = np.round(np.asarray(pts)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(
        image, [arr], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA
    )


def draw_overlay(
    image: BGRImage,
    model: CameraModel,
    template: PitchTemplate,
    *,
    grid_m: float = 5.0,
) -> BGRImage:
    """Project the pitch template (lines, keypoints, a metric grid) onto the image."""
    out = image.copy()
    thickness = max(2, image.shape[1] // 800)
    length, width = template.length_m, template.width_m

    for x in np.arange(grid_m, length, grid_m):
        _draw_world_polyline(
            out, model, np.column_stack([np.full(60, x), np.linspace(0, width, 60)]), _GRID_COLOR, 1
        )
    for y in np.arange(grid_m, width, grid_m):
        _draw_world_polyline(
            out,
            model,
            np.column_stack([np.linspace(0, length, 100), np.full(100, y)]),
            _GRID_COLOR,
            1,
        )

    for p, q in template.lines().values():
        t = np.linspace(0.0, 1.0, 200)[:, None]
        world = np.asarray(p)[None] + t * (np.asarray(q) - np.asarray(p))[None]
        _draw_world_polyline(out, model, world, _LINE_COLOR, thickness)

    keypoints = model.pitch_to_image(list(template.keypoints().values()))
    for px in keypoints[_drawable(keypoints)]:
        cv2.circle(out, (round(px[0]), round(px[1])), thickness * 3, _POINT_COLOR, -1)
    return out


def top_down_view(
    image: BGRImage,
    model: CameraModel,
    template: PitchTemplate,
    *,
    px_per_m: float = 20.0,
    margin_m: float = 3.0,
) -> BGRImage:
    """Warp the camera image into a bird's-eye view of the pitch (far sideline on top)."""
    xs = np.arange(-margin_m, template.length_m + margin_m, 1.0 / px_per_m)
    ys = np.arange(template.width_m + margin_m, -margin_m, -1.0 / px_per_m)
    gx, gy = np.meshgrid(xs, ys)
    pixels = model.pitch_to_image(np.column_stack([gx.ravel(), gy.ravel()]))
    pixels = np.nan_to_num(pixels, nan=-1.0)
    map_x = pixels[:, 0].reshape(gx.shape).astype(np.float32)
    map_y = pixels[:, 1].reshape(gx.shape).astype(np.float32)
    warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return round((x + margin_m) * px_per_m), round((template.width_m + margin_m - y) * px_per_m)

    for p, q in template.lines().values():
        cv2.line(warped, to_px(*p), to_px(*q), _LINE_COLOR, 1, cv2.LINE_AA)
    return np.asarray(warped, dtype=np.uint8)


def pitch_mask(model: CameraModel, template: PitchTemplate, *, margin_m: float = 2.0) -> BGRImage:
    """Binary mask (255 inside) of the pitch area plus a margin, in image pixels.

    Used to ignore people on adjacent pitches. Each pixel is mapped onto the pitch and
    kept if it lands inside the rectangle grown by `margin_m`. (Filling the projected
    pitch outline instead breaks when part of the outline lies outside the lens model's
    valid area, e.g. the near sideline under a high camera: the polygon then cuts a
    straight chord across the pitch.)
    """
    w, h, step = model.image_width, model.image_height, _MASK_STEP_PX
    xs = np.arange(step / 2, w, step)
    ys = np.arange(step / 2, h, step)
    gx, gy = np.meshgrid(xs, ys)
    world = model.image_to_pitch(np.column_stack([gx.ravel(), gy.ravel()]))
    m = margin_m
    with np.errstate(invalid="ignore"):
        inside = (
            (world[:, 0] >= -m)
            & (world[:, 0] <= template.length_m + m)
            & (world[:, 1] >= -m)
            & (world[:, 1] <= template.width_m + m)
        )
    coarse = np.where(inside.reshape(gy.shape), 255, 0).astype(np.uint8)
    mask: BGRImage = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
    return mask
