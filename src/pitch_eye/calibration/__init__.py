"""Lens undistortion and pitch homography (image pixels <-> pitch meters)."""

from pitch_eye.calibration.fit import (
    CalibrationError,
    FitReport,
    Observations,
    fit_camera_model,
)
from pitch_eye.calibration.io import Calibration, load_calibration, save_calibration
from pitch_eye.calibration.model import CameraModel, LensDistortion
from pitch_eye.calibration.pitch import DEFAULT_PITCH, PitchTemplate
from pitch_eye.calibration.render import draw_overlay, pitch_mask, top_down_view

__all__ = [
    "DEFAULT_PITCH",
    "Calibration",
    "CalibrationError",
    "CameraModel",
    "FitReport",
    "LensDistortion",
    "Observations",
    "PitchTemplate",
    "draw_overlay",
    "fit_camera_model",
    "load_calibration",
    "pitch_mask",
    "save_calibration",
    "top_down_view",
]
