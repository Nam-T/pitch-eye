"""Load / save track CSVs and summarize each track (used by post-processing)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pitch_eye.calibration.pitch import DEFAULT_PITCH, PitchTemplate
from pitch_eye.detection.detections import BoolArray, FloatArray

# Columns written as integers; everything else as decimals.
_INT_COLUMNS = frozenset(
    {"frame", "track_id", "class_id", "team", "player_track", "source_track", "filled"}
)


@dataclass(frozen=True, slots=True)
class TrackTable:
    """Column-oriented rows (one per tracked object per frame). Missing values are NaN."""

    columns: dict[str, FloatArray]

    def __post_init__(self) -> None:
        lengths = {len(v) for v in self.columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"Columns have different lengths: {lengths}")

    def __len__(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0

    def __getitem__(self, name: str) -> FloatArray:
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(f"Track table has no column {name!r}") from None

    def filter(self, mask: BoolArray) -> TrackTable:
        return TrackTable({k: v[mask] for k, v in self.columns.items()})

    def with_columns(self, **new: FloatArray) -> TrackTable:
        return TrackTable({**self.columns, **new})

    @classmethod
    def read_csv(cls, path: Path) -> TrackTable:
        with path.open(newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError(f"Empty track file: {path}") from None
            rows = list(reader)
        data = np.full((len(rows), len(header)), np.nan)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                if value != "":
                    data[i, j] = float(value)
        return cls({name: data[:, j] for j, name in enumerate(header)})

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        names = list(self.columns)
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(names)
            for i in range(len(self)):
                writer.writerow(_format(name, self.columns[name][i]) for name in names)


def _format(name: str, value: float) -> str:
    if np.isnan(value):
        return ""
    if name in _INT_COLUMNS:
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


@dataclass(frozen=True, slots=True)
class TrackSummary:
    track_id: int
    start_s: float
    end_s: float
    n_rows: int
    mean_conf: float
    first_xy: FloatArray  # first valid pitch position (m), NaN if none
    last_xy: FloatArray  # last valid pitch position (m), NaN if none
    colored_fraction: float  # share of rows whose torso is mostly colored (wearing a bib)
    torso_ab: FloatArray  # median Lab (a, b) over colored rows, NaN if none
    inside_fraction: float = 1.0  # share of positioned rows with the feet inside the lines

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


MIN_TORSO_SATURATION = 0.25  # torso pixel share that must be colored to count as a bib
LINE_TOLERANCE_M = 0.5  # feet this close outside a line still count as on the pitch


def summarize_tracks(
    table: TrackTable, pitch: PitchTemplate = DEFAULT_PITCH
) -> dict[int, TrackSummary]:
    out: dict[int, TrackSummary] = {}
    ids = table["track_id"].astype(np.int64)
    for tid in np.unique(ids):
        rows = table.filter(ids == tid)
        order = np.argsort(rows["time_s"])
        t = rows["time_s"][order]
        xy = np.column_stack([rows["x_m"], rows["y_m"]])[order]
        valid = ~np.isnan(xy).any(axis=1)
        sat = rows["torso_sat"][order]
        colored = sat >= MIN_TORSO_SATURATION
        tol = LINE_TOLERANCE_M
        inside = (
            (xy[valid, 0] >= -tol)
            & (xy[valid, 0] <= pitch.length_m + tol)
            & (xy[valid, 1] >= -tol)
            & (xy[valid, 1] <= pitch.width_m + tol)
        )
        ab = np.column_stack([rows["torso_a"], rows["torso_b"]])[order][colored]
        out[int(tid)] = TrackSummary(
            track_id=int(tid),
            start_s=float(t[0]),
            end_s=float(t[-1]),
            n_rows=len(t),
            mean_conf=float(np.mean(rows["confidence"])),
            first_xy=xy[valid][0] if valid.any() else np.full(2, np.nan),
            last_xy=xy[valid][-1] if valid.any() else np.full(2, np.nan),
            colored_fraction=float(np.mean(colored)),
            torso_ab=np.nanmedian(ab, axis=0) if len(ab) else np.full(2, np.nan),
            inside_fraction=float(np.mean(inside)) if valid.any() else 0.0,
        )
    return out
