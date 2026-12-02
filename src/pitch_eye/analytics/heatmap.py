"""Where a player (or a team) spent their time: seconds per square metre of the pitch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.detection.detections import BoolArray, FloatArray
from pitch_eye.tracking.table import TrackTable


@dataclass(frozen=True, slots=True)
class Heatmap:
    """`seconds[iy, ix]`: time spent in the cell; x along the pitch, y from the near line."""

    seconds: FloatArray  # (ny, nx)
    cell_m: float
    template: PitchTemplate

    @property
    def total_s(self) -> float:
        return float(self.seconds.sum())


def occupancy(
    table: TrackTable,
    rows: BoolArray,
    template: PitchTemplate,
    *,
    cell_m: float = 0.5,
    blur_m: float = 1.5,
) -> Heatmap:
    """Time per cell for the selected rows, blurred by `blur_m` (position uncertainty)."""
    nx = int(np.ceil(template.length_m / cell_m))
    ny = int(np.ceil(template.width_m / cell_m))
    x, y = table["x_m"][rows], table["y_m"][rows]
    ok = ~(np.isnan(x) | np.isnan(y))
    dt = _frame_seconds(table)
    ix = np.clip((x[ok] / cell_m).astype(np.int64), 0, nx - 1)
    iy = np.clip((y[ok] / cell_m).astype(np.int64), 0, ny - 1)
    grid = np.zeros((ny, nx))
    np.add.at(grid, (iy, ix), dt)
    if blur_m > 0:
        total = grid.sum()
        grid = gaussian_filter(grid, blur_m / cell_m, mode="constant")
        if grid.sum() > 0:
            grid *= total / grid.sum()  # blur at the lines must not lose time
    return Heatmap(grid, cell_m, template)


def _frame_seconds(table: TrackTable) -> float:
    times = np.unique(table["time_s"])
    return float(np.median(np.diff(times))) if len(times) > 1 else 0.0
