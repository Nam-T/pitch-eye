import argparse
from pathlib import Path

import pytest
from test_calibration import TEMPLATE, _ground_truth, _synthetic_observations

from pitch_eye.calibration import DEFAULT_PITCH, Calibration, load_calibration, save_calibration
from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.cli import _resolve_pitch, main


def _args(**kw: float | None) -> argparse.Namespace:
    return argparse.Namespace(**{"length": None, "width": None, "goal_width": None, **kw})


def test_resolve_pitch_uses_base_when_no_flags() -> None:
    assert _resolve_pitch(_args(), DEFAULT_PITCH) == DEFAULT_PITCH
    saved = PitchTemplate(40, 20, 3.0)
    assert _resolve_pitch(_args(), saved) == saved


def test_resolve_pitch_flag_overrides_only_given_fields() -> None:
    resolved = _resolve_pitch(_args(goal_width=5.0), DEFAULT_PITCH)
    assert resolved == PitchTemplate(50.0, 30.0, 5.0)


def test_resolve_pitch_validates() -> None:
    with pytest.raises(ValueError):
        _resolve_pitch(_args(goal_width=99.0), DEFAULT_PITCH)


def _write_calibration(path: Path) -> None:
    truth = _ground_truth()
    obs = _synthetic_observations(truth, noise_px=0.5)
    save_calibration(path, Calibration(truth, TEMPLATE, obs, None, "clip.MP4", 0.0))


def test_refit_keeps_saved_pitch_by_default(tmp_path: Path) -> None:
    path = tmp_path / "calib.json"
    _write_calibration(path)
    assert main(["refit", str(path)]) == 0
    assert load_calibration(path).template == TEMPLATE


def test_refit_overrides_goal_width(tmp_path: Path) -> None:
    path = tmp_path / "calib.json"
    _write_calibration(path)
    assert main(["refit", str(path), "--goal-width", "4.5"]) == 0
    assert load_calibration(path).template == PitchTemplate(50.0, 30.0, 4.5)
