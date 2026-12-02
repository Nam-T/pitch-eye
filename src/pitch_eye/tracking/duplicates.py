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

from pitch_eye.detection.detections import FloatArray, IntArray
from pitch_eye.tracking.table import TrackSummary, TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS, NO_TEAM, UNSURE_TEAM, joined_team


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
        if sb.duration_s > cfg.max_duration_s or team not in BIB_TEAMS:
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


@dataclass(frozen=True, slots=True)
class HandoverConfig:
    # A new id that starts on a player while the old id still lives, and takes over when
    # the old id ends. Measured on the sample match while both ids lived:
    # - same player: 0.07-0.48m apart on the pitch, or image boxes overlapping (IoU 0.49-0.82);
    # - different players: >= 1.2m apart and IoU <= 0.32.
    # The image overlap is needed on the far side: when a player's feet are hidden behind
    # another, the box shrinks and the foot point lands metres away (4.3m once at 51s).
    # When the box shrinks a lot (feet hidden by a player in front), only the head still
    # matches: box tops 0.09-0.29 box widths apart for the same player, >= 0.33 apart
    # for different ones (a box around two players at once is the closest).
    max_overlap_s: float = 2.0  # the old id ends at most this long after the new one starts
    max_distance_m: float = 0.6  # median distance on the pitch while both live ...
    min_iou: float = 0.45  # ... or median overlap of their image boxes ...
    max_head_offset: float = 0.25  # ... or median distance of box tops, in box widths
    max_time_offset_s: float = 0.3  # rows this close in time are compared
    min_pairs: int = 3  # compared rows needed


@dataclass(frozen=True, slots=True)
class Handover:
    track_id: int  # the newer id, renamed to `original_track`
    original_track: int
    overlap_s: float
    distance_m: float  # median while both lived (NaN: feet never mapped)
    iou: float  # median image-box overlap while both lived
    head_offset: float  # median distance of the box tops, in box widths


def find_handovers(
    table: TrackTable,
    summaries: dict[int, TrackSummary],
    teams: dict[int, int],
    cfg: HandoverConfig | None = None,
) -> list[Handover]:
    """Pairs where a second id took over a player before the first id ended.

    Stitching never joins tracks that overlap in time, so without this the player keeps
    the newer id and the original id is lost (or worse, joined to someone else later).
    """
    cfg = cfg or HandoverConfig()
    ids = table["track_id"].astype(np.int64)
    times = table["time_s"]
    xy = np.column_stack([table["x_m"], table["y_m"]])
    boxes = np.column_stack([table["x1"], table["y1"], table["x2"], table["y2"]])
    rows_of = {int(k): np.flatnonzero(ids == k) for k in np.unique(ids)}
    found: list[Handover] = []
    for b, sb in summaries.items():
        for a, sa in summaries.items():
            if a == b or joined_team(teams.get(a, NO_TEAM), teams.get(b, NO_TEAM)) is None:
                continue
            if teams.get(b) == UNSURE_TEAM:
                # The newer id of unknown kit was, on the sample match, a box around two
                # players: merging it bent the player's path off by its box.
                continue
            overlap = sa.end_s - sb.start_s
            if not (0 <= overlap <= cfg.max_overlap_s):
                continue
            if sb.start_s <= sa.start_s or sb.end_s <= sa.end_s:
                continue  # b must start later and outlive a
            pairs = _overlap_pairs(rows_of[a], rows_of[b], sb.start_s, times, cfg)
            if pairs is None:
                continue
            old, new = pairs
            dist = np.linalg.norm(xy[old] - xy[new], axis=1)
            dist = dist[~np.isnan(dist)]
            median_m = float(np.median(dist)) if len(dist) else float("nan")
            iou = float(np.median(_iou(boxes[old], boxes[new])))
            head = float(np.median(_head_offset(boxes[old], boxes[new])))
            if median_m <= cfg.max_distance_m or iou >= cfg.min_iou or head <= cfg.max_head_offset:
                found.append(Handover(b, a, overlap, median_m, iou, head))
    return _one_to_one(found)


def _overlap_pairs(
    old: IntArray, new: IntArray, new_start_s: float, times: FloatArray, cfg: HandoverConfig
) -> tuple[IntArray, IntArray] | None:
    """Rows of the old id after the new id appears, each with the new id's nearest row."""
    old = old[times[old] >= new_start_s - cfg.max_time_offset_s]
    if len(old) == 0 or len(new) < 2:
        return None
    new = new[np.argsort(times[new], kind="stable")]
    new_t = times[new]
    idx = np.clip(np.searchsorted(new_t, times[old]), 1, len(new_t) - 1)
    left_closer = np.abs(times[old] - new_t[idx - 1]) <= np.abs(times[old] - new_t[idx])
    nearest = np.where(left_closer, idx - 1, idx)
    near = np.abs(new_t[nearest] - times[old]) <= cfg.max_time_offset_s
    if near.sum() < cfg.min_pairs:
        return None
    return old[near], new[nearest[near]]


def _iou(a: FloatArray, b: FloatArray) -> FloatArray:
    """Row-wise intersection over union of two (N, 4) xyxy box arrays."""
    wh = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None)
    inter = wh[:, 0] * wh[:, 1]
    union = _area(a) + _area(b) - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _head_offset(a: FloatArray, b: FloatArray) -> FloatArray:
    """Row-wise distance between the top-centre points of two boxes, in box widths."""
    top_a = np.column_stack([(a[:, 0] + a[:, 2]) / 2, a[:, 1]])
    top_b = np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 1]])
    width = np.maximum(a[:, 2] - a[:, 0], b[:, 2] - b[:, 0])
    return np.asarray(np.linalg.norm(top_a - top_b, axis=1) / np.maximum(width, 1.0))


def _area(boxes: FloatArray) -> FloatArray:
    return np.asarray((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))


def _one_to_one(found: list[Handover]) -> list[Handover]:
    """Each id hands over to at most one id and takes over from at most one: best overlap wins."""
    used_old: set[int] = set()
    used_new: set[int] = set()
    kept: list[Handover] = []
    for h in sorted(found, key=lambda h: -h.iou):
        if h.original_track in used_old or h.track_id in used_new:
            continue
        used_old.add(h.original_track)
        used_new.add(h.track_id)
        kept.append(h)
    return kept


def merge_handovers(table: TrackTable, handovers: list[Handover]) -> TrackTable:
    """Give each newer id its original id (following chains); keep the original's rows
    where both have a box in the same frame."""
    if not handovers:
        return table
    parent = {h.track_id: h.original_track for h in handovers}

    def root(tid: int) -> int:
        while tid in parent:
            tid = parent[tid]
        return tid

    ids = table["track_id"].astype(np.int64)
    frames = table["frame"].astype(np.int64)
    new_ids = np.array([root(int(i)) for i in ids], dtype=np.int64)
    # Where two rows of one person share a frame, keep the row of the original id.
    not_original = ids != new_ids
    order = np.lexsort((not_original, frames, new_ids))
    key = np.column_stack([new_ids[order], frames[order]])
    first = np.ones(len(order), dtype=bool)
    first[1:] = (key[1:] != key[:-1]).any(axis=1)
    keep = np.zeros(len(table), dtype=bool)
    keep[order[first]] = True
    return table.with_columns(track_id=new_ids.astype(np.float64)).filter(keep)
