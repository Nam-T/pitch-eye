"""Smooth each player's path on the pitch the way a person moves.

A player's position comes from the bottom of their box, and the box shakes by a few
pixels from frame to frame. Far from the camera one pixel is ~0.15m, so the raw path
jitters (sample match, against a running median: 90th percentile 0.1m near the camera,
0.6m at the far sideline), and 3.5% of frame-to-frame steps imply more than 10 m/s,
faster than anyone runs. Some jumps are not jitter at all: a box that briefly takes in
a neighbour's legs moves the foot point by metres.

`smooth_tracks` runs a constant-velocity Kalman filter and a Rauch-Tung-Striebel
smoother over each player's frames:
- measurement noise grows with the distance from the camera (`noise_m` at the near
  sideline, `+ noise_far * y^2`);
- acceleration is limited (`accel_sigma`): a person speeds up, slows down and turns
  smoothly;
- a position too far from where the player can be is ignored (gate), unless the next
  ones agree with it (the player really went there);
- frames with no detection (`filled` rows) get the smoothed estimate, a curve instead of
  a straight line.

The raw positions stay in `x_m_raw` / `y_m_raw`; `speed_mps` is the smoothed speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.detection.detections import FloatArray, IntArray
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import UNSURE_TEAM


@dataclass(frozen=True, slots=True)
class SmoothConfig:
    # m/s^2, how hard a player changes speed / direction. Sample match, 1.5 to 6: no step
    # above 10 m/s at any value; 4 follows near-camera detections within 0.06m (median).
    accel_sigma: float = 4.0
    noise_m: float = 0.06  # position noise at the near sideline
    noise_far: float = 0.00045  # added per (m from the near sideline)^2
    gate: float = 16.0  # squared Mahalanobis distance; above: an impossible position
    max_rejects: int = 10  # this many ignored in a row: the player did go there, restart


def smooth_tracks(table: TrackTable, cfg: SmoothConfig | None = None) -> TrackTable:
    """Smoothed `x_m`, `y_m` and `speed_mps` per player (raw kept in `*_raw` columns)."""
    cfg = cfg or SmoothConfig()
    x_raw, y_raw = table["x_m"].copy(), table["y_m"].copy()
    x_out, y_out = x_raw.copy(), y_raw.copy()
    speed = np.full(len(table), np.nan)
    players = table["player_track"].astype(np.int64)
    teams = table["team"].astype(np.int64)
    measured = _measured(table)
    for player in np.unique(players):
        rows = np.flatnonzero(players == player)
        if teams[rows[0]] == UNSURE_TEAM:
            continue
        rows = rows[np.argsort(table["time_s"][rows], kind="stable")]
        has = measured[rows] & ~np.isnan(x_raw[rows]) & ~np.isnan(y_raw[rows])
        if has.sum() < 2:
            continue
        lo, hi = np.flatnonzero(has)[[0, -1]]
        span = rows[lo : hi + 1]
        states = _smooth(
            table["time_s"][span],
            np.column_stack([x_raw[span], y_raw[span]]),
            has[lo : hi + 1],
            cfg,
        )
        x_out[span], y_out[span] = states[:, 0], states[:, 1]
        speed[span] = np.hypot(states[:, 2], states[:, 3])
        # Before the first / after the last measurement: hold the smoothed end, standing.
        x_out[rows[:lo]], y_out[rows[:lo]], speed[rows[:lo]] = states[0, 0], states[0, 1], 0.0
        x_out[rows[hi + 1 :]], y_out[rows[hi + 1 :]] = states[-1, 0], states[-1, 1]
        speed[rows[hi + 1 :]] = 0.0
    return table.with_columns(x_m=x_out, y_m=y_out, x_m_raw=x_raw, y_m_raw=y_raw, speed_mps=speed)


def _measured(table: TrackTable) -> IntArray:
    if "filled" not in table.columns:
        return np.ones(len(table), dtype=bool)
    return np.asarray(np.nan_to_num(table["filled"]) == 0)


def _smooth(times: FloatArray, xy: FloatArray, has: IntArray, cfg: SmoothConfig) -> FloatArray:
    """Kalman filter + RTS smoother, state (x, y, vx, vy); returns (n, 4) smoothed states."""
    n = len(times)
    h = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    first = int(np.flatnonzero(has)[0])
    x = np.array([xy[first, 0], xy[first, 1], 0.0, 0.0])
    p = np.diag([1.0, 1.0, 25.0, 25.0])
    xs_pred = np.zeros((n, 4))
    ps_pred = np.zeros((n, 4, 4))
    xs = np.zeros((n, 4))
    ps = np.zeros((n, 4, 4))
    fs = np.zeros((n, 4, 4))
    rejects = 0
    for i in range(n):
        dt = float(times[i] - times[i - 1]) if i else 0.0
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        x = f @ x
        p = f @ p @ f.T + _process_noise(dt, cfg.accel_sigma)
        fs[i], xs_pred[i], ps_pred[i] = f, x, p
        if has[i]:
            z = xy[i]
            r = np.eye(2) * _noise(float(z[1]), cfg) ** 2
            s = h @ p @ h.T + r
            innovation = z - h @ x
            d2 = float(innovation @ np.linalg.solve(s, innovation))
            if d2 <= cfg.gate or rejects >= cfg.max_rejects:
                if d2 > cfg.gate:  # it kept insisting: the player is there, start over
                    x = np.array([z[0], z[1], 0.0, 0.0])
                    p = np.diag([r[0, 0], r[1, 1], 25.0, 25.0])
                else:
                    k = p @ h.T @ np.linalg.inv(s)
                    x = x + k @ innovation
                    p = (np.eye(4) - k @ h) @ p
                rejects = 0
            else:
                rejects += 1
        xs[i], ps[i] = x, p
    for i in range(n - 2, -1, -1):  # Rauch-Tung-Striebel backward pass
        gain = ps[i] @ fs[i + 1].T @ np.linalg.inv(ps_pred[i + 1])
        xs[i] = xs[i] + gain @ (xs[i + 1] - xs_pred[i + 1])
        ps[i] = ps[i] + gain @ (ps[i + 1] - ps_pred[i + 1]) @ gain.T
    return xs


def _noise(y_m: float, cfg: SmoothConfig) -> float:
    far = max(y_m, 0.0)
    return cfg.noise_m + cfg.noise_far * far * far


def _process_noise(dt: float, accel_sigma: float) -> FloatArray:
    """White-noise acceleration, per axis."""
    q1 = np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]) * accel_sigma**2
    q = np.zeros((4, 4))
    q[np.ix_([0, 2], [0, 2])] = q1
    q[np.ix_([1, 3], [1, 3])] = q1
    return q
