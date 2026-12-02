"""Per-player physical numbers: time on the pitch, distance, speed, intensity, sprints.

Input is the cleaned track table (`pitch-eye clean`): one row per player per frame,
smoothed positions in `x_m` / `y_m`, smoothed `speed_mps`, and `filled` > 0 on frames
where the player was not detected and the position was inferred. Every number that
depends on inferred positions also reports how much of it was inferred, so a figure
built mostly on guesses can be read as such.

Speed zones follow the thresholds common in football tracking (km/h: 7.2, 14.4, 19.8,
25.2), in m/s. Amateur 7-a-side players rarely reach the sprint zone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.detection.detections import BoolArray, FloatArray, IntArray
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import UNSURE_TEAM

ZONE_NAMES = ("walking", "jogging", "running", "high_speed", "sprinting")


@dataclass(frozen=True, slots=True)
class StatsConfig:
    zone_edges_mps: tuple[float, ...] = (2.0, 4.0, 5.5, 7.0)  # 7.2 / 14.4 / 19.8 / 25.2 km/h
    effort_min_s: float = 1.0  # a high-speed run or sprint lasts at least this long
    max_step_s: float = 0.2  # rows further apart are not one continuous movement
    # Top speed: best distance covered in this long, as usual in football tracking. The
    # fastest single frame was a spike on the sample match (a box cut by the image edge:
    # 8.7 m/s "peak" inside 2s that covered 6.7m).
    peak_window_s: float = 1.0
    peak_min_detected: float = 0.8  # share of the window that must be detected


@dataclass(frozen=True, slots=True)
class PlayerStats:
    player: int
    team: int
    time_on_pitch_s: float
    detected_share: float  # share of that time the player was actually detected
    distance_m: float
    inferred_distance_m: float  # part of distance_m on frames with no detection
    meters_per_minute: float
    mean_speed_mps: float
    top_speed_mps: float  # best 1s average, on windows that were mostly detected
    zone_distance_m: dict[str, float]
    high_speed_runs: int  # >= zone 4 edge (5.5 m/s) for >= effort_min_s
    sprints: int  # >= last zone edge (7 m/s) for >= effort_min_s

    @property
    def top_speed_kmh(self) -> float:
        return self.top_speed_mps * 3.6


def player_stats(table: TrackTable, cfg: StatsConfig | None = None) -> list[PlayerStats]:
    """Stats for every player of a known team (or keeper), longest on the pitch first."""
    cfg = cfg or StatsConfig()
    players = table["player_track"].astype(np.int64)
    teams = table["team"].astype(np.int64)
    out: list[PlayerStats] = []
    for player in np.unique(players):
        rows = np.flatnonzero(players == player)
        if teams[rows[0]] == UNSURE_TEAM:
            continue
        rows = rows[np.argsort(table["time_s"][rows], kind="stable")]
        out.append(_one(table, rows, int(player), int(teams[rows[0]]), cfg))
    return sorted(out, key=lambda s: (-s.time_on_pitch_s, s.player))


def _one(
    table: TrackTable, rows: IntArray, player: int, team: int, cfg: StatsConfig
) -> PlayerStats:
    t = table["time_s"][rows]
    x, y = table["x_m"][rows], table["y_m"][rows]
    detected = _detected(table)[rows]
    speed = _speed(table, rows, t, x, y)

    dt = np.diff(t)
    step = np.hypot(np.diff(x), np.diff(y))
    continuous = (dt > 0) & (dt <= cfg.max_step_s) & ~np.isnan(step)
    step = np.where(continuous, step, 0.0)
    step_dt = np.where(continuous, dt, 0.0)
    step_inferred = ~(detected[1:] & detected[:-1])
    step_speed = np.where(continuous, (speed[1:] + speed[:-1]) / 2, 0.0)

    time_on = float(step_dt.sum())
    distance = float(step.sum())
    edges = np.asarray(cfg.zone_edges_mps)
    zone = np.searchsorted(edges, np.nan_to_num(step_speed), side="right")
    zones = {name: float(step[zone == i].sum()) for i, name in enumerate(ZONE_NAMES)}
    detected_time = float(step_dt[~step_inferred].sum())
    top = _peak_speed(t, x, y, detected, cfg)
    return PlayerStats(
        player=player,
        team=team,
        time_on_pitch_s=time_on,
        detected_share=detected_time / time_on if time_on else 0.0,
        distance_m=distance,
        inferred_distance_m=float(step[step_inferred].sum()),
        meters_per_minute=distance / time_on * 60 if time_on else 0.0,
        mean_speed_mps=distance / time_on if time_on else 0.0,
        top_speed_mps=top,
        zone_distance_m=zones,
        high_speed_runs=_efforts(t, speed, edges[-2], cfg.effort_min_s, cfg.max_step_s),
        sprints=_efforts(t, speed, edges[-1], cfg.effort_min_s, cfg.max_step_s),
    )


def _peak_speed(
    t: FloatArray, x: FloatArray, y: FloatArray, detected: BoolArray, cfg: StatsConfig
) -> float:
    """Best average speed over `peak_window_s`, from path length on mostly-detected windows."""
    if len(t) < 2:
        return float("nan")
    step = np.nan_to_num(np.hypot(np.diff(x), np.diff(y)))
    step[np.diff(t) > cfg.max_step_s] = 0.0
    path = np.concatenate([[0.0], np.cumsum(step)])
    seen = np.concatenate([[0], np.cumsum(detected.astype(np.int64))])
    end = np.searchsorted(t, t + cfg.peak_window_s, side="left")
    ok = end < len(t)
    i, j = np.flatnonzero(ok), end[ok]
    if len(i) == 0:
        return float("nan")
    span = t[j] - t[i]
    detected_share = (seen[j + 1] - seen[i]) / (j - i + 1)
    good = (span >= cfg.peak_window_s * 0.9) & (detected_share >= cfg.peak_min_detected)
    if not good.any():
        return float("nan")
    return float(np.max((path[j] - path[i])[good] / span[good]))


def _detected(table: TrackTable) -> BoolArray:
    if "filled" not in table.columns:
        return np.ones(len(table), dtype=bool)
    return np.asarray(np.nan_to_num(table["filled"]) == 0)


def _speed(
    table: TrackTable, rows: IntArray, t: FloatArray, x: FloatArray, y: FloatArray
) -> FloatArray:
    if "speed_mps" in table.columns:
        return np.asarray(np.nan_to_num(table["speed_mps"][rows]), dtype=np.float64)
    # Unsmoothed table: central differences (noisy; run `clean` without --no-smooth).
    if len(t) < 2:
        return np.zeros(len(t))
    return np.asarray(
        np.nan_to_num(np.hypot(np.gradient(x, t), np.gradient(y, t))), dtype=np.float64
    )


def _efforts(
    t: FloatArray, speed: FloatArray, threshold: float, min_s: float, max_step_s: float
) -> int:
    """Runs at or above `threshold` lasting at least `min_s` (a gap ends a run)."""
    count, start, last = 0, None, None
    for ti, fast in zip(t, speed >= threshold, strict=True):
        if fast and start is not None and last is not None and ti - last <= max_step_s:
            last = ti
            continue
        if start is not None and last is not None and last - start >= min_s:
            count += 1
        start, last = (ti, ti) if fast else (None, None)
    if start is not None and last is not None and last - start >= min_s:
        count += 1
    return count
