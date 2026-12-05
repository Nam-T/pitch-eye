"""The ball's path from YOLO's ball candidates (`detection.ball`).

YOLO calls many things a ball: on sample 20261117 (sixth chapter, 100-120s) about 3
candidates per frame on the pitch, most of them not the ball. The ball is chosen in
steps, each checked on crops:

1. Still objects: a spare ball or a cone at the line is a candidate in the same 0.5m cell
   for most of the video (`static_*`); a real ball rests a few seconds at most.
2. Size: a box much smaller or larger than a 22cm ball would be at that place on the
   pitch is something else (`size_ratio`). YOLO's box around the real, often blurred
   ball was 1.3-2.2x the ball; a static object and a player's shorts 0.2-0.7x.
3. On a body: a candidate inside a player's box, above its lowest part, is a sleeve, a
   hand or shorts (`body_share`): 97% of a false track on a sleeve, 0-10% of the ball.
   Unless a skeleton (`detection.pose`) shows it at an ankle (`foot_reach` body heights,
   nearer than a wrist or a hip): a player near the camera dribbling has the ball inside
   their box, high up in it. On sample 20261117 (fourth chapter, 37.7-40.4s) the real
   ball at a dribbler's feet was dropped for almost 3 seconds without this.
4. The path: at most one candidate per frame, each reachable from the one before (a
   kicked ball's speed, short gaps), for the most confidence, with a penalty for every
   jump the ball could not make (`jump_cost`). Chosen per candidate, not from linked
   tracklets: a tracklet picked a far-side candidate up at its start and then lost to the
   real ball's tracklet it overlapped.

Positions on the pitch use the bottom of the box: the ball on the ground. A ball in the
air is placed further from the camera than it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.calibration.model import CameraModel
from pitch_eye.detection.ball import BallCandidates
from pitch_eye.detection.cache import DetectionCache
from pitch_eye.detection.detections import BoolArray, FloatArray, IntArray
from pitch_eye.detection.pose import ANKLES, HIPS, WRISTS, Poses
from pitch_eye.tracking.table import TrackTable

BALL_DIAMETER_M = 0.22


@dataclass(frozen=True, slots=True)
class BallConfig:
    static_cell_m: float = 0.5
    static_min_span_s: float = 10.0  # seen in the cell over at least this long ...
    static_min_share: float = 0.25  # ... in at least this share of the frames
    size_ratio: tuple[float, float] = (0.9, 3.5)  # box / expected ball size in pixels
    body_share: float = 0.7  # top share of a person box where no ball is taken
    foot_reach: float = 0.3  # ... except this close to an ankle, in body heights
    keypoint_conf: float = 0.3  # a keypoint seen at least this sure
    reach_m: float = 0.7  # link: within this plus the ball's top speed x the gap
    max_speed_mps: float = 30.0
    max_gap_s: float = 0.3  # a candidate follows one at most this much earlier
    lone_cost: float = 0.05  # taken off each candidate: a weak box alone is not worth it
    move_cost: float = 0.02  # per metre between two linked candidates: nearer first
    jump_cost: float = 1.0  # starting afresh: the ball lost or a wrong candidate before
    fill_gap_s: float = 0.5  # gaps up to this long are interpolated in the output


def pitch_positions(cands: BallCandidates, model: CameraModel) -> FloatArray:
    """Where each candidate touches the pitch (bottom centre of its box), NaN if off map."""
    x1, _, x2, y2 = cands.xyxy.T
    xy: FloatArray = model.image_to_pitch(np.column_stack([(x1 + x2) / 2.0, y2]))
    return xy


def expected_size_px(model: CameraModel, xy: FloatArray) -> FloatArray:
    """Pixel size of a ball lying at each pitch position (the larger image axis)."""
    out = np.full(len(xy), np.nan)
    ok = np.isfinite(xy).all(axis=1)
    if not ok.any():
        return out
    at = model.pitch_to_image(xy[ok])
    along = model.pitch_to_image(xy[ok] + [BALL_DIAMETER_M, 0.0])
    across = model.pitch_to_image(xy[ok] + [0.0, BALL_DIAMETER_M])
    out[ok] = np.maximum(np.linalg.norm(along - at, axis=1), np.linalg.norm(across - at, axis=1))
    return out


def static_candidates(cands: BallCandidates, xy: FloatArray, cfg: BallConfig) -> BoolArray:
    """Candidates in a cell where something sits for a long share of the video."""
    out = np.zeros(len(cands), dtype=bool)
    ok = np.isfinite(xy).all(axis=1)
    if not ok.any():
        return out
    cell = np.round(xy[ok] / cfg.static_cell_m).astype(np.int64)
    rows = np.flatnonzero(ok)
    _, inverse = np.unique(cell, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    for k in np.unique(inverse):
        members = rows[inverse == k]
        frames = np.unique(cands.frame[members])
        span_s = (frames[-1] - frames[0]) / cands.fps
        if span_s >= cfg.static_min_span_s and len(frames) >= (
            cfg.static_min_share * span_s * cands.fps
        ):
            out[members] = True
    return out


def on_a_body(cands: BallCandidates, people: DetectionCache, share: float) -> BoolArray:
    """Candidates whose centre lies in a person box, above its lowest `1 - share`."""
    out = np.zeros(len(cands), dtype=bool)
    if len(people) == 0 or len(cands) == 0:
        return out
    order = np.argsort(people.frame, kind="stable")
    frames = people.frame[order]
    lo = np.searchsorted(frames, cands.frame, side="left")
    hi = np.searchsorted(frames, cands.frame, side="right")
    centres = cands.centers
    for i in np.flatnonzero(hi > lo):
        x1, y1, x2, y2 = people.xyxy[order[lo[i] : hi[i]]].T
        cx, cy = centres[i]
        inside = (cx > x1) & (cx < x2) & (cy > y1) & (cy < y1 + share * (y2 - y1))
        out[i] = bool(inside.any())
    return out


def at_a_foot(cands: BallCandidates, poses: Poses, cfg: BallConfig) -> BoolArray:
    """Candidates within `foot_reach` body heights of an ankle, and nearer to it than to
    a wrist or a hip (a ball held in the hands or a fist by the hip is not at the feet)."""
    out = np.zeros(len(cands), dtype=bool)
    by_frame = poses.by_frame()
    centres = cands.centers
    for i, f in enumerate(cands.frame.tolist()):
        for row in by_frame.get(int(f), []):
            foot = poses.nearest(row, centres[i], ANKLES, cfg.keypoint_conf)
            other = poses.nearest(row, centres[i], WRISTS + HIPS, cfg.keypoint_conf)
            if foot < cfg.foot_reach and foot < other:
                out[i] = True
                break
    return out


def plausible(
    cands: BallCandidates,
    xy: FloatArray,
    people: DetectionCache,
    model: CameraModel,
    cfg: BallConfig,
    poses: Poses | None = None,
) -> BoolArray:
    """Candidates that may be the ball: steps 1-3 of the module doc."""
    w = cands.xyxy[:, 2] - cands.xyxy[:, 0]
    h = cands.xyxy[:, 3] - cands.xyxy[:, 1]
    with np.errstate(invalid="ignore"):
        ratio = np.maximum(w, h) / expected_size_px(model, xy)
    lo, hi = cfg.size_ratio
    sized = (ratio >= lo) & (ratio <= hi)
    body = on_a_body(cands, people, cfg.body_share)
    if poses is not None and body.any():
        body &= ~at_a_foot(cands, poses, cfg)
    return np.isfinite(xy).all(axis=1) & sized & ~static_candidates(cands, xy, cfg) & ~body


def choose_path(
    cands: BallCandidates, xy: FloatArray, keep: BoolArray, cfg: BallConfig
) -> IntArray:
    """At most one candidate per frame, for the most confidence (module doc, step 4).

    Longest path through the candidates in time order: each may follow one up to
    `max_gap_s` earlier that the ball can reach (distance <= `reach_m` + top speed x
    gap; nearer is better, `move_cost` per metre), or start afresh after the best path
    so far for `jump_cost` (the ball lost, or a wrong candidate before). Returns rows in
    time order."""
    rows = np.flatnonzero(keep)
    rows = rows[np.argsort(cands.frame[rows], kind="stable")]
    if not len(rows):
        return rows
    frame = cands.frame[rows]
    pos = xy[rows]
    gain = cands.confidence[rows] - cfg.lone_cost
    best = np.zeros(len(rows))
    prev = np.full(len(rows), -1, dtype=np.int64)
    window = cfg.max_gap_s * cands.fps
    top, top_at = 0.0, -1  # best path among rows of earlier frames
    starts = np.flatnonzero(np.r_[True, np.diff(frame) > 0])
    ends = np.r_[starts[1:], len(rows)]
    first = 0  # first row inside the window
    for lo, hi in zip(starts.tolist(), ends.tolist(), strict=True):
        f = frame[lo]
        while frame[first] < f - window:
            first += 1
        for i in range(lo, hi):
            best[i], prev[i] = top - cfg.jump_cost + gain[i], top_at
            if top_at < 0:
                best[i] = gain[i]
            if first < lo:
                gap_s = (f - frame[first:lo]) / cands.fps
                dist = np.linalg.norm(pos[first:lo] - pos[i], axis=1)
                ok = dist <= cfg.reach_m + cfg.max_speed_mps * gap_s
                if ok.any():
                    via = np.where(ok, best[first:lo] - cfg.move_cost * dist, -np.inf)
                    j = int(np.argmax(via))
                    if via[j] + gain[i] > best[i]:
                        best[i], prev[i] = via[j] + gain[i], first + j
        here = lo + int(np.argmax(best[lo:hi]))
        if best[here] > top:
            top, top_at = float(best[here]), here
    chain: list[int] = []
    k = top_at
    while k >= 0:
        chain.append(k)
        k = int(prev[k])
    return rows[np.array(chain[::-1], dtype=np.int64)]


def ball_track(
    cands: BallCandidates,
    people: DetectionCache,
    model: CameraModel,
    cfg: BallConfig | None = None,
    poses: Poses | None = None,
) -> TrackTable:
    """One row per processed frame where the ball is known: measured or, across gaps up
    to `fill_gap_s`, interpolated (`filled` 1). Columns: frame, time_s, x_px, y_px, x_m,
    y_m, confidence, filled. With `poses`, a ball at a foot is kept (module doc, step 3)."""
    cfg = cfg or BallConfig()
    xy = pitch_positions(cands, model)
    rows = choose_path(cands, xy, plausible(cands, xy, people, model, cfg, poses), cfg)
    time_of = dict(zip(cands.frame_index.tolist(), cands.frame_time_s.tolist(), strict=True))
    frame = cands.frame[rows].astype(np.float64)
    px = cands.centers[rows]
    cols = {
        "frame": frame,
        "time_s": np.array([time_of[int(f)] for f in frame]),
        "x_px": px[:, 0],
        "y_px": px[:, 1],
        "x_m": xy[rows, 0],
        "y_m": xy[rows, 1],
        "confidence": cands.confidence[rows],
        "filled": np.zeros(len(rows)),
    }
    return _fill_short_gaps(cols, cands, cfg)


def _fill_short_gaps(
    cols: dict[str, FloatArray], cands: BallCandidates, cfg: BallConfig
) -> TrackTable:
    frame = cols["frame"]
    if len(frame) < 2:
        return TrackTable(cols)
    grid = cands.frame_index
    times = cands.frame_time_s
    step = max(1, int(np.median(np.diff(grid)))) if len(grid) > 1 else 1
    max_gap = cfg.fill_gap_s * cands.fps * step
    new: dict[str, list[FloatArray]] = {k: [v] for k, v in cols.items()}
    for a, b in zip(range(len(frame) - 1), range(1, len(frame)), strict=True):
        gap = frame[b] - frame[a]
        if gap <= step or gap > max_gap:
            continue
        lo, hi = np.searchsorted(grid, [frame[a] + 1, frame[b]])
        mid = grid[lo:hi].astype(np.float64)
        if not len(mid):
            continue
        w = (mid - frame[a]) / gap
        new["frame"].append(mid)
        new["time_s"].append(times[lo:hi])
        for k in ("x_px", "y_px", "x_m", "y_m"):
            new[k].append(cols[k][a] + w * (cols[k][b] - cols[k][a]))
        new["confidence"].append(np.zeros(len(mid)))
        new["filled"].append(np.ones(len(mid)))
    merged = {k: np.concatenate(v) for k, v in new.items()}
    order = np.argsort(merged["frame"], kind="stable")
    return TrackTable({k: v[order] for k, v in merged.items()})
