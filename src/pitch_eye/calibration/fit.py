"""Fit a CameraModel from clicked landmarks (exact points + points along lines)."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from pitch_eye.calibration.model import (
    DISTORTION_PARAMS,
    CameraModel,
    FloatArray,
    LensDistortion,
    apply_homography,
)
from pitch_eye.calibration.pitch import PitchTemplate, Point, Segment

_N_HOMOGRAPHY_PARAMS = 8
# Distortion models from richest to none; the richest one with enough clicks is used
# (`margin` extra constraints beyond the parameter count, to avoid overfitting).
# Chosen by leave-one-out on real SuperView clicks plus synthetic-data checks: the full
# model halves the real leave-one-out error vs (k1, k2, kx) without overfitting.
_DISTORTION_TIERS: tuple[tuple[tuple[str, ...], int], ...] = (
    (DISTORTION_PARAMS, 8),
    (("k1", "k2", "kx"), 4),
    ((), 0),
)
_LINE_SAMPLES = 96
_LINE_EXTENSION = 0.15  # extend segments so clicks near the ends still match
# Ridge penalty per distortion parameter (in normalized-image residual units; 1px at 4K
# is ~5e-4). Unpenalized, the higher-order terms (k3, kx2) overfit click noise and
# extrapolate badly (up to ~1m on synthetic data); at 0.1 they stay near 0 unless the
# data clearly needs them (real SuperView clicks still pull kx2 > 0).
_DEFAULT_REGULARIZATION = 1e-4
_REGULARIZATION: dict[str, float] = {"k3": 1e-1, "kx2": 1e-1}


class CalibrationError(ValueError):
    """Raised when the clicked landmarks are insufficient or inconsistent."""


@dataclass(slots=True)
class Observations:
    """Clicked image pixels: exact keypoints, and free points lying on known lines."""

    points: dict[str, Point] = field(default_factory=dict)
    lines: dict[str, list[Point]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": {k: list(v) for k, v in self.points.items()},
            "lines": {k: [list(p) for p in v] for k, v in self.lines.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Observations:
        return cls(
            points={k: (float(v[0]), float(v[1])) for k, v in data.get("points", {}).items()},
            lines={
                k: [(float(p[0]), float(p[1])) for p in v] for k, v in data.get("lines", {}).items()
            },
        )


@dataclass(frozen=True, slots=True)
class FitReport:
    """Fit quality. Meters are what matter: near the camera 1m spans many pixels,
    far away only a few, so pixel errors are not comparable across the image."""

    rms_px: float
    max_px: float
    rms_m: float
    max_m: float
    per_landmark_px: dict[str, float]
    per_landmark_m: dict[str, float]
    distortion_params: tuple[str, ...]
    n_constraints: int

    @property
    def distortion_fitted(self) -> bool:
        return bool(self.distortion_params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rms_px": self.rms_px,
            "max_px": self.max_px,
            "rms_m": self.rms_m,
            "max_m": self.max_m,
            "per_landmark_px": self.per_landmark_px,
            "per_landmark_m": self.per_landmark_m,
            "distortion_params": list(self.distortion_params),
            "n_constraints": self.n_constraints,
        }

    def summary(self) -> str:
        dist = (
            f"distortion params: {', '.join(self.distortion_params)}"
            if self.distortion_params
            else "distortion NOT fitted (need more clicks)"
        )
        lines = [
            f"Error on pitch: RMS {self.rms_m:.2f}m, max {self.max_m:.2f}m "
            f"(image: RMS {self.rms_px:.1f}px, max {self.max_px:.1f}px)",
            f"{self.n_constraints} constraints, {dist}",
        ]
        width = max((len(n) for n in self.per_landmark_m), default=0)
        lines += [
            f"  {name:<{width}}  {self.per_landmark_m[name]:5.2f}m  "
            f"({self.per_landmark_px[name]:5.1f}px)"
            for name in self.per_landmark_m
        ]
        return "\n".join(lines)


def _validate_names(obs: Observations, template: PitchTemplate) -> None:
    unknown_points = set(obs.points) - set(template.keypoints())
    unknown_lines = set(obs.lines) - set(template.lines())
    if unknown_points or unknown_lines:
        raise CalibrationError(
            f"Unknown landmarks: {sorted(unknown_points | unknown_lines)} "
            "(goal posts require --goal-width)"
        )


def _fit_image_line(points: FloatArray) -> FloatArray:
    """Homogeneous line (a, b, c) through points, by total least squares."""
    mean = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - mean)
    normal = vt[-1]
    return np.array([normal[0], normal[1], -normal @ mean])


def _world_intersection(a: Segment, b: Segment) -> Point | None:
    (p1, p2), (p3, p4) = a, b
    d1 = np.subtract(p2, p1)
    d2 = np.subtract(p4, p3)
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / denom
    return (float(p1[0] + t * d1[0]), float(p1[1] + t * d1[1]))


def _initial_correspondences(
    model_shell: CameraModel, obs: Observations, template: PitchTemplate
) -> tuple[FloatArray, FloatArray]:
    """Pitch<->normalized-image pairs for the initial homography (no distortion).

    Uses clicked keypoints, plus intersections of clicked lines (e.g. far sideline x
    goal line -> far corner), which covers corners hidden from the camera view.
    """
    keypoints = template.keypoints()
    world: list[Point] = [keypoints[name] for name in obs.points]
    image: list[FloatArray] = [model_shell.normalize(p)[0] for p in obs.points.values()]

    tpl_lines = template.lines()
    image_lines = {
        name: _fit_image_line(model_shell.normalize(pts))
        for name, pts in obs.lines.items()
        if len(pts) >= 2
    }
    for name_a, name_b in combinations(sorted(image_lines), 2):
        world_pt = _world_intersection(tpl_lines[name_a], tpl_lines[name_b])
        if world_pt is None:
            continue
        cross = np.cross(image_lines[name_a], image_lines[name_b])
        if abs(cross[2]) < 1e-12:
            continue
        world.append(world_pt)
        image.append(cross[:2] / cross[2])

    return np.asarray(world, dtype=np.float64), np.asarray(image, dtype=np.float64)


def _unpack(params: FloatArray, names: tuple[str, ...]) -> tuple[FloatArray, LensDistortion]:
    h = np.append(params[:_N_HOMOGRAPHY_PARAMS], 1.0).reshape(3, 3)
    values = {n: float(v) for n, v in zip(names, params[_N_HOMOGRAPHY_PARAMS:], strict=True)}
    return h, LensDistortion(**values)


def _point_to_polyline(points: FloatArray, polyline: FloatArray) -> FloatArray:
    """Distance from each point to a polyline (NaN vertices are dropped)."""
    poly = polyline[~np.isnan(polyline).any(axis=1)]
    if len(poly) < 2:
        return np.full(len(points), 1e3)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0.0, 1.0)
    closest = a[None] + t[..., None] * ab[None]
    dists: FloatArray = np.linalg.norm(points[:, None, :] - closest, axis=-1).min(axis=1)
    return dists


def _sample_segment(segment: Segment) -> FloatArray:
    t = np.linspace(-_LINE_EXTENSION, 1.0 + _LINE_EXTENSION, _LINE_SAMPLES)
    p = np.asarray(segment[0], dtype=np.float64)
    q = np.asarray(segment[1], dtype=np.float64)
    samples: FloatArray = p[None] + t[:, None] * (q - p)[None]
    return samples


def fit_camera_model(
    obs: Observations,
    template: PitchTemplate,
    image_size: tuple[int, int],
    *,
    fit_distortion: bool = True,
) -> tuple[CameraModel, FitReport]:
    """Fit homography (+ lens distortion when enough constraints) to the clicks."""
    _validate_names(obs, template)
    width, height = image_size
    shell = CameraModel(width, height, np.eye(3))

    world_init, image_init = _initial_correspondences(shell, obs, template)
    if len(world_init) < 4:
        usable_lines = sorted(n for n, pts in obs.lines.items() if len(pts) >= 2)
        raise CalibrationError(
            f"Need at least 4 reference points, got {len(world_init)} "
            f"(clicked points: {sorted(obs.points) or 'none'}; "
            f"lines with >=2 clicks: {usable_lines or 'none'}). "
            "Click the 4 goal post bases, and >=2 points on each visible line "
            "(far sideline, both goal lines, halfway line)."
        )
    h0, _ = cv2.findHomography(world_init, image_init, 0)
    if h0 is None or not np.isfinite(h0).all() or abs(h0[2, 2]) < 1e-12:
        raise CalibrationError("Initial homography failed: are the reference points collinear?")
    h0 = h0 / h0[2, 2]

    keypoints = template.keypoints()
    tpl_lines = template.lines()
    point_names = list(obs.points)
    point_world = np.asarray([keypoints[n] for n in point_names], dtype=np.float64).reshape(-1, 2)
    point_image = shell.normalize(list(obs.points.values())) if obs.points else np.empty((0, 2))
    line_items = [
        (name, shell.normalize(pts), _sample_segment(tpl_lines[name]))
        for name, pts in obs.lines.items()
        if pts
    ]

    n_constraints = 2 * len(point_names) + sum(len(p) for _, p, _ in line_items)
    names: tuple[str, ...] = ()
    if fit_distortion:
        names = next(
            tier
            for tier, margin in _DISTORTION_TIERS
            if n_constraints >= _N_HOMOGRAPHY_PARAMS + len(tier) + margin
        )

    def residuals(params: FloatArray) -> FloatArray:
        h, dist = _unpack(params, names)
        parts: list[FloatArray] = []
        if len(point_names):
            projected = dist.distort(apply_homography(h, point_world))
            parts.append(np.nan_to_num(projected - point_image, nan=1e3).ravel())
        for _, clicked, samples in line_items:
            poly = dist.distort(apply_homography(h, samples))
            parts.append(_point_to_polyline(clicked, poly))
        if len(params) > _N_HOMOGRAPHY_PARAMS:
            weights = np.array([_REGULARIZATION.get(n, _DEFAULT_REGULARIZATION) for n in names])
            parts.append(weights * params[_N_HOMOGRAPHY_PARAMS:])
        return np.concatenate(parts)

    x0 = np.concatenate([h0.ravel()[:_N_HOMOGRAPHY_PARAMS], np.zeros(len(names))])
    result = least_squares(residuals, x0, x_scale="jac", method="trf")
    h, dist = _unpack(result.x, names)
    model = CameraModel(width, height, h, dist)

    return model, _build_report(model, obs, template, names, n_constraints)


def _distance_to_line_m(points: FloatArray, segment: Segment) -> FloatArray:
    """Perpendicular distance (m) from pitch points to the infinite line of a segment."""
    p = np.asarray(segment[0], dtype=np.float64)
    q = np.asarray(segment[1], dtype=np.float64)
    direction = (q - p) / np.linalg.norm(q - p)
    rel = points - p
    dist: FloatArray = np.abs(rel[:, 0] * direction[1] - rel[:, 1] * direction[0])
    return dist


def _build_report(
    model: CameraModel,
    obs: Observations,
    template: PitchTemplate,
    distortion_params: tuple[str, ...],
    n_constraints: int,
) -> FitReport:
    keypoints = template.keypoints()
    tpl_lines = template.lines()
    per_px: dict[str, float] = {}
    per_m: dict[str, float] = {}
    all_px: list[float] = []
    all_m: list[float] = []

    for name, pixel in obs.points.items():
        projected = model.pitch_to_image(keypoints[name])[0]
        err_px = float(np.linalg.norm(projected - np.asarray(pixel)))
        back = model.image_to_pitch(pixel)[0]
        err_m = float(np.linalg.norm(back - np.asarray(keypoints[name])))
        per_px[name], per_m[name] = err_px, err_m
        all_px.append(err_px)
        all_m.append(err_m)

    for name, pixels in obs.lines.items():
        if not pixels:
            continue
        clicked = np.asarray(pixels, dtype=np.float64)
        poly = model.pitch_to_image(_sample_segment(tpl_lines[name]))
        errs_px = _point_to_polyline(clicked, poly)
        errs_m = _distance_to_line_m(model.image_to_pitch(clicked), tpl_lines[name])
        per_px[name] = float(np.sqrt(np.mean(errs_px**2)))
        per_m[name] = float(np.sqrt(np.nanmean(errs_m**2)))
        all_px.extend(errs_px.tolist())
        all_m.extend(errs_m.tolist())

    px = np.asarray(all_px)
    m = np.asarray(all_m)
    m = np.where(np.isnan(m), np.inf, m)  # a click the model cannot map back is a failure
    return FitReport(
        rms_px=float(np.sqrt(np.mean(px**2))) if len(px) else 0.0,
        max_px=float(px.max()) if len(px) else 0.0,
        rms_m=float(np.sqrt(np.mean(m**2))) if len(m) else 0.0,
        max_m=float(m.max()) if len(m) else 0.0,
        per_landmark_px=per_px,
        per_landmark_m=per_m,
        distortion_params=distortion_params,
        n_constraints=n_constraints,
    )
