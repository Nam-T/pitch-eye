"""Fold duplicate tracks into the track of the same person.

When someone walks in front of a player, the detector sometimes boxes the pair as one and
sometimes the player alone, and the tracker gives the second box its own id. The two ids
then take turns on ONE person: frame by frame either one is present, rarely both. Two
teammates running side by side look different: both are detected in the same frames.

A short track is a duplicate of a longer one of the same team when it stays close to it
(median distance) and the two are rarely in the same frame. Its rows join the longer track,
and in frames where both have a box, its row is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.tracking.table import TrackSummary, TrackTable
from pitch_eye.tracking.teams import NO_TEAM


@dataclass(frozen=True, slots=True)
class DuplicateConfig:
    max_duration_s: float = 10.0  # only short tracks can be duplicates
    max_shared_frames: float = 0.3  # share of the duplicate's frames where both have a box
    max_distance_m: float = 2.5  # median distance to the host
    max_time_offset_s: float = 0.5  # host row this close in time counts as "near"
    min_near: float = 0.7  # share of the duplicate's rows with a host row near in time


@dataclass(frozen=True, slots=True)
class Duplicate:
    track_id: int
    host_track: int
    distance_m: float
    shared_frames: float


def find_duplicates(
    table: TrackTable,
    summaries: dict[int, TrackSummary],
    teams: dict[int, int],
    cfg: DuplicateConfig | None = None,
) -> list[Duplicate]:
    cfg = cfg or DuplicateConfig()
    ids = table["track_id"].astype(np.int64)
    times = table["time_s"]
    frames = table["frame"].astype(np.int64)
    xy = np.column_stack([table["x_m"], table["y_m"]])
    rows_of = {int(k): np.flatnonzero(ids == k) for k in np.unique(ids)}
    found: list[Duplicate] = []
    for b, sb in summaries.items():
        team = teams.get(b, NO_TEAM)
        if sb.duration_s > cfg.max_duration_s or team == NO_TEAM:
            continue
        best: Duplicate | None = None
        for a, sa in summaries.items():
            if a == b or teams.get(a, NO_TEAM) != team or sa.duration_s <= sb.duration_s:
                continue
            if sa.start_s > sb.start_s + cfg.max_time_offset_s:
                continue
            if sa.end_s < sb.end_s - cfg.max_time_offset_s:
                continue
            cand = _compare(rows_of[a], rows_of[b], times, frames, xy, cfg)
            if cand is None:
                continue
            dist, shared = cand
            if best is None or dist < best.distance_m:
                best = Duplicate(b, a, dist, shared)
        if best is not None:
            found.append(best)
    return found


def _compare(
    host: np.ndarray,
    dup: np.ndarray,
    times: np.ndarray,
    frames: np.ndarray,
    xy: np.ndarray,
    cfg: DuplicateConfig,
) -> tuple[float, float] | None:
    """(median distance, shared-frame share) if `dup` behaves like a duplicate of `host`."""
    shared = float(np.isin(frames[dup], frames[host]).mean())
    if shared > cfg.max_shared_frames:
        return None
    host_t = times[host]
    order = np.argsort(host_t)
    host_t, host_xy = host_t[order], xy[host][order]
    idx = np.clip(np.searchsorted(host_t, times[dup]), 1, len(host_t) - 1)
    left_closer = np.abs(times[dup] - host_t[idx - 1]) <= np.abs(times[dup] - host_t[idx])
    nearest = np.where(left_closer, idx - 1, idx)
    near = np.abs(host_t[nearest] - times[dup]) <= cfg.max_time_offset_s
    if near.mean() < cfg.min_near:
        return None
    dist = np.linalg.norm(xy[dup][near] - host_xy[nearest[near]], axis=1)
    dist = dist[~np.isnan(dist)]
    if len(dist) == 0:
        return None
    median = float(np.median(dist))
    return (median, shared) if median <= cfg.max_distance_m else None


def fold_duplicates(table: TrackTable, duplicates: list[Duplicate]) -> TrackTable:
    """Give duplicate rows their host's id; drop them where the host already has a box."""
    if not duplicates:
        return table
    host_of = {d.track_id: d.host_track for d in duplicates}
    ids = table["track_id"].astype(np.int64)
    frames = table["frame"].astype(np.int64)
    keep = np.ones(len(table), dtype=bool)
    for dup, host in host_of.items():
        host_frames = frames[ids == host]
        keep &= ~((ids == dup) & np.isin(frames, host_frames))
    new_ids = np.array([host_of.get(int(i), int(i)) for i in ids], dtype=np.float64)
    return table.with_columns(track_id=new_ids).filter(keep)
