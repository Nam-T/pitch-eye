"""Save / load calibration files (JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pitch_eye.calibration.fit import FitReport, Observations
from pitch_eye.calibration.model import CameraModel
from pitch_eye.calibration.pitch import PitchTemplate

FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class Calibration:
    model: CameraModel
    template: PitchTemplate
    observations: Observations
    report: FitReport | None
    source_video: str | None = None
    source_time_s: float | None = None


def save_calibration(path: Path, calib: Calibration) -> None:
    data: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "source": {"video": calib.source_video, "time_s": calib.source_time_s},
        "pitch": calib.template.to_dict(),
        "camera": calib.model.to_dict(),
        "observations": calib.observations.to_dict(),
        "report": calib.report.to_dict() if calib.report else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def load_calibration(path: Path) -> Calibration:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read calibration file {path}: {exc}") from exc
    version = data.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported calibration format_version {version} in {path}")
    source = data.get("source") or {}
    return Calibration(
        model=CameraModel.from_dict(data["camera"]),
        template=PitchTemplate.from_dict(data["pitch"]),
        observations=Observations.from_dict(data.get("observations", {})),
        report=None,  # recomputed on demand; stored only for humans
        source_video=source.get("video"),
        source_time_s=source.get("time_s"),
    )


def draft_path(calibration_path: Path) -> Path:
    """Where in-progress clicks are autosaved, next to the calibration file."""
    return calibration_path.with_name(calibration_path.stem + ".clicks.json")


def save_draft(path: Path, template: PitchTemplate, observations: Observations) -> None:
    """Autosave clicks (no fitted model yet) so a crash or quit never loses work."""
    data = {
        "format_version": FORMAT_VERSION,
        "pitch": template.to_dict(),
        "observations": observations.to_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def load_draft(path: Path) -> tuple[PitchTemplate, Observations]:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read draft clicks file {path}: {exc}") from exc
    return PitchTemplate.from_dict(data["pitch"]), Observations.from_dict(
        data.get("observations", {})
    )
