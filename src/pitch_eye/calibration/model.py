"""Camera model: pitch plane (meters) <-> image pixels, with lens distortion.

Forward mapping (pitch -> image):
1. Homography H maps a pitch point to undistorted, normalized image coords `u`
   (origin at the image center, scaled by half the image width).
2. Distortion maps `u` to distorted normalized coords `d`:
       r^2 = ux^2 + uy^2
       f   = 1 + k1*r^2 + k2*r^4 + k3*r^6   # radial (barrel) distortion
       h   = 1 + kx*ux^2 + kx2*ux^4         # extra horizontal stretch (GoPro SuperView)
       d   = (ux * f * h, uy * f)
   A free distortion center was tried and rejected: it trades off against the
   homography and produced physically implausible fits on real clicks.
3. Pixels: p = image_center + d * (width / 2).

The inverse (image -> pitch) undoes distortion by fixed-point iteration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

_UNDISTORT_ITERATIONS = 100
_UNDISTORT_TOLERANCE = 1e-9
# The image spans |u| <= ~1.15 (normalized by half width). Beyond a generous margin the
# distortion polynomial is meaningless (it can explode or fold back into the image).
_MAX_VALID_RADIUS = 2.0


def _as_points(points: ArrayLike) -> FloatArray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected points with shape (N, 2), got {arr.shape}")
    return arr


def apply_homography(h: FloatArray, points: FloatArray) -> FloatArray:
    """Apply a 3x3 homography; points mapping to infinity / behind become NaN."""
    homog = np.column_stack([points, np.ones(len(points))]) @ h.T
    w = homog[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = homog[:, :2] / w
    out[(w[:, 0] <= 1e-12)] = np.nan
    return out


@dataclass(frozen=True, slots=True)
class LensDistortion:
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    kx: float = 0.0
    kx2: float = 0.0

    def _gains(self, u: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Per-axis gains: distorted = u * gains."""
        r2 = u[:, 0] ** 2 + u[:, 1] ** 2
        ux2 = u[:, 0] ** 2
        radial = 1.0 + self.k1 * r2 + self.k2 * r2**2 + self.k3 * r2**3
        horizontal = 1.0 + self.kx * ux2 + self.kx2 * ux2**2
        return radial * horizontal, radial

    def is_valid(self, u: FloatArray) -> NDArray[np.bool_]:
        """Where the model is trustworthy: finite, near the image, and monotonic.

        Monotonic = moving outward in `u` always moves outward in the image
        (d(r*f)/dr > 0 radially, and the same for the horizontal SuperView term).
        """
        r2 = u[:, 0] ** 2 + u[:, 1] ** 2
        ux2 = u[:, 0] ** 2
        with np.errstate(invalid="ignore"):
            radial_ok = 1.0 + 3.0 * self.k1 * r2 + 5.0 * self.k2 * r2**2 + 7.0 * self.k3 * r2**3 > 0
            horizontal_ok = 1.0 + 3.0 * self.kx * ux2 + 5.0 * self.kx2 * ux2**2 > 0
            near_ok = r2 <= _MAX_VALID_RADIUS**2
        valid: NDArray[np.bool_] = np.isfinite(u).all(axis=1) & radial_ok & horizontal_ok & near_ok
        return valid

    def distort(self, u: FloatArray) -> FloatArray:
        """Undistorted -> distorted normalized coords; NaN outside the valid region."""
        gx, gy = self._gains(u)
        out = np.column_stack([u[:, 0] * gx, u[:, 1] * gy])
        out[~self.is_valid(u)] = np.nan
        return out

    def undistort(self, d: FloatArray) -> FloatArray:
        """Invert `distort`; returns NaN where the iteration does not converge."""
        u = d.copy()
        for _ in range(_UNDISTORT_ITERATIONS):
            gx, gy = self._gains(u)
            with np.errstate(divide="ignore", invalid="ignore"):
                u_next = np.column_stack([d[:, 0] / gx, d[:, 1] / gy])
            if np.nanmax(np.abs(u_next - u), initial=0.0) < _UNDISTORT_TOLERANCE:
                u = u_next
                break
            u = u_next
        residual = np.linalg.norm(self.distort(u) - d, axis=1)
        u[~(residual < 1e-6)] = np.nan
        return u

    def to_dict(self) -> dict[str, float]:
        return {f: float(getattr(self, f)) for f in DISTORTION_PARAMS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LensDistortion:
        return cls(**{f: float(data.get(f, 0.0)) for f in DISTORTION_PARAMS})


DISTORTION_PARAMS: tuple[str, ...] = ("k1", "k2", "k3", "kx", "kx2")


@dataclass(frozen=True, slots=True)
class CameraModel:
    image_width: int
    image_height: int
    homography: FloatArray  # 3x3: pitch meters -> undistorted normalized image coords
    distortion: LensDistortion = field(default_factory=LensDistortion)

    @property
    def center(self) -> FloatArray:
        return np.array([self.image_width / 2.0, self.image_height / 2.0])

    @property
    def scale(self) -> float:
        return self.image_width / 2.0

    def normalize(self, pixels: ArrayLike) -> FloatArray:
        return (_as_points(pixels) - self.center) / self.scale

    def denormalize(self, normalized: FloatArray) -> FloatArray:
        return normalized * self.scale + self.center

    def pitch_to_image(self, pitch_points: ArrayLike) -> FloatArray:
        u = apply_homography(self.homography, _as_points(pitch_points))
        return self.denormalize(self.distortion.distort(u))

    def image_to_pitch(self, pixels: ArrayLike) -> FloatArray:
        u = self.distortion.undistort(self.normalize(pixels))
        return apply_homography(np.linalg.inv(self.homography), u)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "homography": self.homography.tolist(),
            "distortion": self.distortion.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraModel:
        h = np.asarray(data["homography"], dtype=np.float64)
        if h.shape != (3, 3):
            raise ValueError(f"homography must be 3x3, got {h.shape}")
        return cls(
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            homography=h,
            distortion=LensDistortion.from_dict(data.get("distortion", {})),
        )
