"""Cut a track where the tracker jumped onto a teammate.

Two players of the same team brush past each other and ByteTrack sometimes carries an id
from one to the other. Their bibs are the same colour, so `split.split_tracks` (bib votes)
cannot see it. On sample 20261117 at 84.1s, track 158 jumped 2.6m onto a teammate 2.5m
away, and two players swapped ids for the rest of the match.

The appearance space learned from the match (`identity.fit_identity`) can see it: the
track looks like someone else after the contact, and like the teammate it touched.
Both must hold, which is far stricter than a threshold alone:

- before vs after the contact (up to `window_s` each side): further apart than
  `min_change` (same track, 10s halves: median 0.09, 95th percentile 0.21, max 0.28;
  the swap: 0.33);
- after vs the teammate just before the contact: clearly nearer, by `min_ratio`
  (the swap: 0.15 vs 0.33).

The cut goes where the foot position jumped most during the contact. The piece after it
becomes a new track; stitching's later steps (`roster.assign_roster`) decide whose it is.

Where there are no clear crops to compare (a crowd at the far line), a lasting jump is
cut on its geometry alone when both ends say two people were there: a teammate was just
lost at the landing point, and a new track of the team starts where the jump left from,
within `pickup_s` (sample 20261117, second chapter, 5.4s: a track jumped 4.5m in 0.3s
onto a teammate lost there, and the player it left was picked up 0.3s later by a new
track). With crops on both sides, appearance still decides.

A jump can also leave a goalkeeper for a player (`find_kit_jumps`): bib votes
(`split.split_tracks`) do not cut "no bib" to "bib", since a bib in shadow reads as no bib
for a moment. Seconds of no bib on one side of a lasting jump and a clear bib on the other
are not shadow (sample 20261117, fourth chapter, 362s: 18s at the goal line with
0.02-0.13 of the torso coloured, a 10m jump, then a yellow bib at 0.6-0.9).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.detection.detections import FloatArray, IntArray
from pitch_eye.tracking.appearance import RowSamples
from pitch_eye.tracking.identity import IdentityModel
from pitch_eye.tracking.table import MIN_TORSO_SATURATION, TrackTable

KIT_CHANGE = -1  # `Swap.other_track` of a jump between kits: no teammate involved


@dataclass(frozen=True, slots=True)
class SwapConfig:
    contact_m: float = 2.5  # teammates this close can be swapped by the tracker
    window_s: float = 10.0
    min_crops: int = 8
    min_change: float = 0.25
    min_ratio: float = 1.5
    edge_s: float = 2.0  # contacts this near a track's start or end: nothing to cut
    episode_gap_s: float = 1.0
    # The teammate is not always tracked at the moment of the jump (sample 20261117: its
    # track was lost 1.5s earlier). A jump that lasts (median position over `jump_window_s`
    # after vs before moves this far) is a candidate too, with every teammate seen
    # within `contact_m` of where it landed in the `lookback_s` before.
    jump_m: float = 1.5
    jump_window_s: float = 0.3
    lookback_s: float = 2.0
    pickup_s: float = 1.0  # a new track starts where the jump left from this soon
    min_after_s: float = 0.5  # a cut on geometry alone leaves at least this much after
    # A jump between kits: `kit_window_s` each side, at least `kit_min_rows` rows, the
    # share of rows wearing a bib at most `pale_share` on one side, `bib_share` on the other.
    kit_window_s: float = 3.0
    kit_min_rows: int = 30
    pale_share: float = 0.2
    bib_share: float = 0.6


@dataclass(frozen=True, slots=True)
class Swap:
    track_id: int
    other_track: int
    time_s: float
    new_track_id: int
    change: float  # before vs after (NaN: cut on geometry alone)
    to_other: float  # after vs the teammate (NaN: cut on geometry alone)


def find_swaps(
    table: TrackTable,
    samples: RowSamples,
    model: IdentityModel,
    team: dict[int, int],
    cfg: SwapConfig | None = None,
) -> list[Swap]:
    """Where a track switched to a same-team track it touched (see module doc)."""
    cfg = cfg or SwapConfig()
    ids = table["track_id"].astype(np.int64)
    frames = table["frame"].astype(np.int64)
    times = table["time_s"]
    xy = np.column_stack([table["x_m"], table["y_m"]])
    crop_track = ids[samples.rows]
    crop_time = times[samples.rows]

    def embed(track: int, t0: float, t1: float) -> FloatArray | None:
        rows = (crop_track == track) & (crop_time >= t0) & (crop_time <= t1)
        if rows.sum() < cfg.min_crops:
            return None
        return model.embed(samples.descriptors[rows])

    swaps: list[Swap] = []
    next_id = int(ids.max()) + 1
    jumps = _jumps(ids, times, xy, team, cfg)
    origin = {(t, o, tc): xy0 for t, o, tc, xy0 in jumps}
    candidates = _contacts(ids, frames, times, xy, team, cfg) + [j[:3] for j in jumps]
    for track, other, tc in sorted(set(candidates), key=lambda c: c[2]):
        rows = np.flatnonzero(ids == track)
        start, end = times[rows].min(), times[rows].max()
        before = embed(track, tc - cfg.window_s, tc - 0.3)
        after = embed(track, tc + 0.3, tc + cfg.window_s)
        mate = embed(other, tc - cfg.window_s, tc)
        if before is None or after is None or mate is None:
            left = origin.get((track, other, tc))
            if (
                left is None
                or end - tc < cfg.min_after_s
                or not _lost_at_landing(ids, times, other, tc, cfg)
                or not _picked_up(ids, times, xy, team, track, other, tc, left, cfg)
            ):
                continue
            change = to_other = float("nan")
        else:
            if tc - start < cfg.edge_s or end - tc < cfg.edge_s:
                continue
            change = float(np.linalg.norm(after - before))
            to_other = float(np.linalg.norm(after - mate))
            if change < cfg.min_change or to_other * cfg.min_ratio > change:
                continue
        cut = _biggest_step(times[rows], xy[rows], tc, cfg.episode_gap_s)
        if any(s.track_id == track and abs(s.time_s - cut) < cfg.window_s for s in swaps):
            continue
        swaps.append(Swap(track, other, cut, next_id, change, to_other))
        next_id += 1
    return swaps


def find_kit_jumps(table: TrackTable, first_id: int, cfg: SwapConfig | None = None) -> list[Swap]:
    """Where a track jumped between a no-bib kit and a bib (see module doc); new ids from
    `first_id`."""
    cfg = cfg or SwapConfig()
    ids = table["track_id"].astype(np.int64)
    times = table["time_s"]
    xy = np.column_stack([table["x_m"], table["y_m"]])
    bib = table["torso_sat"] >= MIN_TORSO_SATURATION
    out: list[Swap] = []
    w = cfg.jump_window_s
    for track in np.unique(ids):
        rows = np.flatnonzero(ids == track)
        rows = rows[np.argsort(times[rows])]
        t, p, b = times[rows], xy[rows], bib[rows]
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        last_cut = -np.inf
        for k in np.flatnonzero(step > cfg.jump_m / 2):
            tj = float(t[k + 1])
            if tj - last_cut < cfg.kit_window_s:
                continue
            before = (t >= tj - w) & (t < tj)
            after = (t >= tj) & (t <= tj + w)
            if not before.any() or not after.any():
                continue
            moved = np.nanmedian(p[after], axis=0) - np.nanmedian(p[before], axis=0)
            if not np.linalg.norm(moved) >= cfg.jump_m:
                continue
            kit_before = (t >= tj - cfg.kit_window_s) & (t < tj)
            kit_after = (t >= tj) & (t <= tj + cfg.kit_window_s)
            if kit_before.sum() < cfg.kit_min_rows or kit_after.sum() < cfg.kit_min_rows:
                continue
            share = sorted((float(b[kit_before].mean()), float(b[kit_after].mean())))
            if share[0] <= cfg.pale_share and share[1] >= cfg.bib_share:
                out.append(Swap(int(track), KIT_CHANGE, tj, first_id + len(out), np.nan, np.nan))
                last_cut = tj
    return out


def cut_swaps(table: TrackTable, swaps: list[Swap]) -> TrackTable:
    """Rows of a swapped track from the cut on get the new track id (in time order)."""
    ids = table["track_id"].copy()
    times = table["time_s"]
    for s in sorted(swaps, key=lambda s: s.time_s):
        rows = (ids == s.track_id) & (times >= s.time_s)
        ids[rows] = s.new_track_id
    return table.with_columns(track_id=ids)


def _contacts(
    ids: IntArray,
    frames: IntArray,
    times: FloatArray,
    xy: FloatArray,
    team: dict[int, int],
    cfg: SwapConfig,
) -> list[tuple[int, int, float]]:
    """(track, teammate, middle time) of every contact episode between teammates."""
    order = np.argsort(frames, kind="stable")
    bounds = np.flatnonzero(np.diff(frames[order])) + 1
    hits: dict[tuple[int, int], list[float]] = {}
    for rows in np.split(order, bounds):
        if len(rows) < 2:
            continue
        p = xy[rows]
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
        for i, j in zip(*np.nonzero(d < cfg.contact_m), strict=True):
            a, b = int(ids[rows[i]]), int(ids[rows[j]])
            if a != b and team.get(a) is not None and team.get(a) == team.get(b):
                hits.setdefault((a, b), []).append(float(times[rows[i]]))
    out: list[tuple[int, int, float]] = []
    for (a, b), ts in hits.items():
        ts.sort()
        episode = [ts[0]]
        for t in [*ts[1:], np.inf]:
            if t - episode[-1] > cfg.episode_gap_s:
                out.append((a, b, float(np.median(episode))))
                episode = []
            if np.isfinite(t):
                episode.append(t)
    return sorted(out, key=lambda c: c[2])


def _jumps(
    ids: IntArray, times: FloatArray, xy: FloatArray, team: dict[int, int], cfg: SwapConfig
) -> list[tuple[int, int, float, FloatArray]]:
    """(track, teammate near the landing point, time, where it left from) of every
    lasting position jump."""
    out: list[tuple[int, int, float, FloatArray]] = []
    w = cfg.jump_window_s
    for track in np.unique(ids):
        g = team.get(int(track))
        if g is None:
            continue
        rows = np.flatnonzero(ids == track)
        rows = rows[np.argsort(times[rows])]
        t, p = times[rows], xy[rows]
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for k in np.flatnonzero(step > cfg.jump_m / 2):
            tj = float(t[k + 1])
            before = p[(t >= tj - w) & (t < tj)]
            after = p[(t >= tj) & (t <= tj + w)]
            if len(before) == 0 or len(after) == 0:
                continue
            land = np.nanmedian(after, axis=0)
            left = np.nanmedian(before, axis=0)
            if np.linalg.norm(land - left) < cfg.jump_m:
                continue
            near = (
                (times >= tj - cfg.lookback_s)
                & (times < tj)
                & (ids != track)
                & (np.linalg.norm(xy - land, axis=1) < cfg.contact_m)
            )
            for other in np.unique(ids[near]):
                if team.get(int(other)) == g:
                    out.append((int(track), int(other), tj, left))
    return out


def _lost_at_landing(
    ids: IntArray, times: FloatArray, other: int, tj: float, cfg: SwapConfig
) -> bool:
    """The teammate's track ends by the jump: the jumping track took their place."""
    t = times[ids == other]
    return bool(len(t)) and tj - cfg.lookback_s <= float(t.max()) <= tj + cfg.jump_window_s


def _picked_up(
    ids: IntArray,
    times: FloatArray,
    xy: FloatArray,
    team: dict[int, int],
    track: int,
    other: int,
    tj: float,
    left: FloatArray,
    cfg: SwapConfig,
) -> bool:
    """A new track of the team starts where the jump left from, right after it."""
    g = team.get(track)
    for cand in np.unique(ids[(times >= tj - cfg.jump_window_s) & (times <= tj + cfg.pickup_s)]):
        if int(cand) in (track, other) or team.get(int(cand)) != g:
            continue
        rows = np.flatnonzero(ids == cand)
        first = rows[np.argmin(times[rows])]
        if (
            tj - cfg.jump_window_s <= times[first] <= tj + cfg.pickup_s
            and np.linalg.norm(xy[first] - left) < cfg.contact_m
        ):
            return True
    return False


def _biggest_step(times: FloatArray, xy: FloatArray, near_s: float, within_s: float) -> float:
    """Time of the largest frame-to-frame foot jump within `within_s` of `near_s`."""
    order = np.argsort(times)
    t, p = times[order], xy[order]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    idx = np.flatnonzero(np.abs(t[1:] - near_s) <= within_s)
    if len(idx) == 0 or not np.isfinite(step[idx]).any():
        return near_s
    k = idx[int(np.nanargmax(step[idx]))]
    return float(t[k + 1])
