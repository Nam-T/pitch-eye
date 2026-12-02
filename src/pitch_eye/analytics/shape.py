"""Team shape: where each player plays on average, and how compact the team is.

Only the six bib players of each team count (keepers wear no bib and are not assigned to
a team). Per frame: the centroid of the team, its length (spread along the pitch) and
width (spread across it). Spread is measured between the 2nd and 5th of the six players,
so one player far up front or back does not stretch the whole shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS


@dataclass(frozen=True, slots=True)
class AveragePosition:
    player: int
    team: int
    x_m: float
    y_m: float
    spread_m: float  # RMS distance from the average position: how much they roam


@dataclass(frozen=True, slots=True)
class TeamShape:
    team: int
    time_s: FloatArray  # (n,) frames with all players of the team on the map
    centroid: FloatArray  # (n, 2)
    length_m: FloatArray  # (n,)
    width_m: FloatArray  # (n,)

    def summary(self) -> dict[str, float]:
        if len(self.time_s) == 0:
            return {}
        return {
            "frames": float(len(self.time_s)),
            "centroid_x_m": float(np.median(self.centroid[:, 0])),
            "centroid_y_m": float(np.median(self.centroid[:, 1])),
            "length_m": float(np.median(self.length_m)),
            "width_m": float(np.median(self.width_m)),
        }


def average_positions(table: TrackTable, min_time_s: float = 30.0) -> list[AveragePosition]:
    """Players of a bib team on the map at least `min_time_s` (a late substitute's few
    seconds say nothing about where they play)."""
    players = table["player_track"].astype(np.int64)
    teams = table["team"].astype(np.int64)
    out: list[AveragePosition] = []
    for player in np.unique(players):
        rows = players == player
        team = int(teams[rows][0])
        xy = np.column_stack([table["x_m"][rows], table["y_m"][rows]])
        xy = xy[~np.isnan(xy).any(axis=1)]
        if team not in BIB_TEAMS or len(xy) == 0:
            continue
        if len(xy) * _frame_seconds(table) < min_time_s:
            continue
        mean = xy.mean(axis=0)
        spread = float(np.sqrt(((xy - mean) ** 2).sum(axis=1).mean()))
        out.append(AveragePosition(int(player), team, float(mean[0]), float(mean[1]), spread))
    return out


def team_shape(table: TrackTable, team: int, players_on: int = 6) -> TeamShape:
    """Shape on every frame where exactly `players_on` players of the team are on the map."""
    rows = table["team"].astype(np.int64) == team
    frames = table["frame"][rows].astype(np.int64)
    times, xs, ys = table["time_s"][rows], table["x_m"][rows], table["y_m"][rows]
    order = np.argsort(frames, kind="stable")
    frames, times, xs, ys = frames[order], times[order], xs[order], ys[order]
    bounds = np.flatnonzero(np.diff(frames)) + 1
    t_out: list[float] = []
    c_out: list[FloatArray] = []
    l_out: list[float] = []
    w_out: list[float] = []
    for idx in np.split(np.arange(len(frames)), bounds):
        if len(idx) != players_on:
            continue
        x, y = xs[idx], ys[idx]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        t_out.append(float(times[idx[0]]))
        c_out.append(np.array([x.mean(), y.mean()]))
        l_out.append(_inner_spread(x))
        w_out.append(_inner_spread(y))
    return TeamShape(
        team,
        np.asarray(t_out),
        np.asarray(c_out).reshape(-1, 2),
        np.asarray(l_out),
        np.asarray(w_out),
    )


def _frame_seconds(table: TrackTable) -> float:
    times = np.unique(table["time_s"])
    return float(np.median(np.diff(times))) if len(times) > 1 else 0.0


def _inner_spread(values: FloatArray) -> float:
    v = np.sort(values)
    return float(v[-2] - v[1]) if len(v) >= 4 else float(v[-1] - v[0])
