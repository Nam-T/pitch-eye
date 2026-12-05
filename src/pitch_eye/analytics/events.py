"""Match events from the ball's path and the players': passes, shots, goals, assists and
tackles.

Everything starts from who has the ball. With skeletons (`detection.pose`, the
`pose` step) a player has it when they touch it: an ankle at the ball in the image
(`touch_body` body heights) while the ball slows down or turns there, so a ball in the
air above a player or rolling past them is nobody's, and a one-touch pass counts.
Players near the ball with no skeleton in a frame (their box was lost) and every frame
without skeletons fall back to distance: a player has the ball while it is within
`control_m` of their feet (the ball's position is its box bottom on the pitch, the
player's their foot point), for runs `min_control_s` or longer. On sample 20261117
(fourth chapter, 40 actions checked on video every 0.2s) distance got 5 right, 4 wrong
and missed 6; touches got 11 right, none wrong. Between two possessions the ball went
from one player to the next, and that move is read as:

- the same player: nothing (a dribble, the ball briefly too far);
- a teammate: a completed pass;
- not a teammate, from within `shot_max_m` of the other team's goal: a shot when the
  ball flies fast (`shot_speed_mps`) toward the goal mouth, when that goal's keeper is
  next to have it (a save: on target), or when it leaves the pitch over that end line
  within `wide_s` (off target);
- an opponent, the ball having travelled `duel_m` or more: a pass that missed (the
  opponent intercepted it); less: the opponent tackled the player (won it at their feet).
  Opponents taking it back and forth within `duel_s` is one duel, one change of hands;
- off the pitch: a pass that missed;
- not to a teammate, kicked away fast from within `clear_m` of the own goal: a
  clearance, not a missed pass;
- not to a teammate, from a lone touch (with touches: shorter than `min_control_s`,
  the ball never controlled): nothing, a block or a poke at the ball (sample 20261117,
  second chapter: a sliding tackle that sent the ball out read as a missed pass).

With touches, a player's lone touch followed within `duel_s` by an opponent having the
ball is a foot put in while pressing, not a possession (`_drop_presses`); a holder by
distance needs `min_control_s`, as without skeletons.

Goals come from kick-offs: the ball resting on the centre spot (`kick_off_rest_s`) and
lying still there (`still_s`), not at the video's start, means the team kicking off has
just conceded. The right goal is outside the picture, so a goal is rarely seen going in.
It went in at the start of the last stretch out of sight (`goal_gap_s`) before the
kick-off that began near the goal conceded (or an earlier one, if the ball was only seen
by the net in between: being fetched; or if it was lost on the goal line and then only
seen carried back). The scorer is the last player to have had the ball before that, if
of the scoring team; else nobody saw who scored (`UNKNOWN`). The assist goes to the
teammate whose pass started the scorer's possession. Passes and tackles from the goal to
the kick-off are dropped (the ball is dead).

The goalkeepers wear no bib: each is put in the team they pass to most often (two
keepers: on different teams).

Every event can be checked on video and corrected in `events_review.json` (`apply_review`).
"""

from __future__ import annotations

import csv
import dataclasses
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.detection.detections import BoolArray, FloatArray, IntArray
from pitch_eye.detection.pose import ANKLES, Poses
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import NO_TEAM

PASS, SHOT, GOAL, TACKLE, CLEARANCE = "pass", "shot", "goal", "tackle", "clearance"
COMPLETE, MISSED = "complete", "missed"
ON_TARGET, OFF_TARGET = "on_target", "off_target"
OWN_GOAL = "own_goal"
WON = "won"
UNKNOWN = -1  # player of a goal nobody was seen to score: the ball was lost from sight
DEFAULT_GOAL_WIDTH_M = 3.6


@dataclass(frozen=True, slots=True)
class EventConfig:
    control_m: float = 1.2
    min_control_s: float = 0.15
    merge_gap_s: float = 1.0  # the same player again within this: one possession
    duel_m: float = 3.0
    duel_s: float = 0.6  # back and forth between opponents this quickly: one duel
    shot_speed_mps: float = 8.0
    shot_max_m: float = 22.0
    shot_wide_m: float = 2.0  # aimed this far outside a post still counts as a shot
    speed_window_s: float = 0.3  # ball speed after a possession, over this long
    in_goal_m: float = 0.3  # ball this far past the goal line, between the posts
    out_m: float = 0.5  # ball this far past a line: off the pitch
    # Kick-off: the ball resting on the centre spot this long, not at the start
    centre_m: float = 1.5
    kick_off_rest_s: float = 2.0
    kick_off_after_s: float = 5.0  # a rest starting earlier is the video's own start
    still_s: float = 1.5  # ... and lying still (within `still_m`) this long: not dribbled
    still_m: float = 0.5
    scorer_window_s: float = 90.0  # the scorer had the ball at most this long before
    goal_gap_s: float = 1.5  # the ball out of sight this long after going in
    wide_s: float = 2.5  # a shot wide leaves over the end line this soon
    net_m: float = 6.0  # seen only this close to the goal between two gaps: fetched
    goal_line_m: float = 1.0  # lost from sight this close to the goal line: in the net
    back_m: float = 1.0  # carried back to the centre: never nearer the goal than this
    touch_body: float = 0.3  # with poses: an ankle this close to the ball (body heights)
    slow_body: float = 0.1  # ... and the ball slower than this (body heights per frame)
    turn_body: float = 0.08  # ... or changing velocity by more than this
    touch_frames: int = 4  # velocity over this many frames before and after
    keypoint_conf: float = 0.3
    clear_m: float = 10.0  # a ball kicked away fast (`shot_speed_mps`) this near the own
    # goal, to nobody of the team: a clearance, not a missed pass


@dataclass(frozen=True, slots=True)
class Possession:
    player: int
    team: int
    start_s: float
    end_s: float
    start_xy: FloatArray
    end_xy: FloatArray


@dataclass(frozen=True, slots=True)
class Event:
    time_s: float
    kind: str  # PASS, SHOT, GOAL, TACKLE
    outcome: str  # COMPLETE / MISSED, ON_TARGET / OFF_TARGET, GOAL / OWN_GOAL, WON
    player: int  # passer, shooter, scorer (last touch for an own goal), tackler
    team: int
    other: int | None = None  # receiver / interceptor, assist, player tackled
    x_m: float = float("nan")
    y_m: float = float("nan")
    seen: bool = True  # False: inferred (a goal in the goal outside the picture)


@dataclass(frozen=True, slots=True)
class MatchEvents:
    possessions: list[Possession]
    events: list[Event]
    keeper_team: dict[int, int] = field(default_factory=dict)


def possessions(
    players: TrackTable, ball: TrackTable, cfg: EventConfig, poses: Poses | None = None
) -> list[Possession]:
    """Runs of the ball at one player's feet (module doc): by touches at the ankles with
    `poses`, else by distance on the pitch."""
    if poses is not None:
        who, team, touched = _foot_holders(players, ball, poses, cfg)
        return _drop_presses(_runs(ball, who, team, touched, cfg), cfg)
    frame = players["frame"].astype(np.int64)
    order = np.argsort(frame, kind="stable")
    frames = frame[order]
    pid = players["player_track"][order]
    pteam = players["team"][order]
    pxy = np.column_stack([players["x_m"][order], players["y_m"][order]])
    bframe = ball["frame"].astype(np.int64)
    bxy = np.column_stack([ball["x_m"], ball["y_m"]])
    lo = np.searchsorted(frames, bframe, side="left")
    hi = np.searchsorted(frames, bframe, side="right")
    who = np.full(len(ball), -1, dtype=np.int64)
    team = np.full(len(ball), NO_TEAM, dtype=np.int64)
    for i in range(len(ball)):
        if hi[i] == lo[i] or not np.isfinite(bxy[i]).all():
            continue
        d = np.linalg.norm(pxy[lo[i] : hi[i]] - bxy[i], axis=1)
        d = np.where(np.isfinite(d) & np.isfinite(pid[lo[i] : hi[i]]), d, np.inf)
        j = int(np.argmin(d))
        if d[j] <= cfg.control_m:
            who[i], team[i] = int(pid[lo[i] + j]), int(pteam[lo[i] + j])
    return _runs(ball, who, team, np.zeros(len(ball), dtype=bool), cfg)


def _runs(
    ball: TrackTable, who: IntArray, team: IntArray, touched: BoolArray, cfg: EventConfig
) -> list[Possession]:
    """Possessions from each ball row's holder (-1: nobody): the same holder again within
    `merge_gap_s` continues a run, another ends it. A run is kept if it has a touch
    (`touched`) or lasts `min_control_s`: by distance alone, a player running past the
    ball is near it for an instant."""
    bxy = np.column_stack([ball["x_m"], ball["y_m"]])
    t = ball["time_s"]
    out: list[Possession] = []
    i = 0
    while i < len(ball):
        if who[i] < 0:
            i += 1
            continue
        j = i
        k = i + 1
        while k < len(ball) and t[k] - t[j] <= cfg.merge_gap_s:
            if who[k] >= 0:
                if who[k] != who[i]:
                    break
                j = k
            k += 1
        if touched[i : j + 1].any() or t[j] - t[i] >= cfg.min_control_s:
            out.append(
                Possession(int(who[i]), int(team[i]), float(t[i]), float(t[j]), bxy[i], bxy[j])
            )
        i = j + 1
    return _merge(out, cfg)


def _drop_presses(poss: list[Possession], cfg: EventConfig) -> list[Possession]:
    """A touch while pressing is not having the ball. A player's lone touch (a run shorter
    than `min_control_s`) followed within `duel_s` by an opponent having it was a foot put
    in, the opponent kept the ball (sample 20261117: a defender's foot at the ball for one
    frame read as their possession, then as a missed pass to the player they pressed)."""
    out: list[Possession] = []
    for k, p in enumerate(poss):
        nxt = poss[k + 1] if k + 1 < len(poss) else None
        lone = p.end_s - p.start_s < cfg.min_control_s
        if (
            lone
            and nxt is not None
            and nxt.start_s - p.end_s <= cfg.duel_s
            and p.team >= 0
            and nxt.team >= 0
            and nxt.team != p.team
        ):
            continue
        out.append(p)
    return _merge(out, cfg)


def _foot_holders(
    players: TrackTable, ball: TrackTable, poses: Poses, cfg: EventConfig
) -> tuple[IntArray, IntArray, BoolArray]:
    """Who touches the ball at each ball row (module doc, touches).

    The player with an ankle within `touch_body` body heights of the ball in the image,
    the nearest such, if the ball slows down (`slow_body`) or turns (`turn_body`) there:
    a ball rolling past a foot is not touched. In a short gap the ball was hidden in
    (`filled`), its interpolated spot and the ball's velocity either side of the gap
    tell: a keeper kicking it hides it behind their leg. A player near the ball with no skeleton in
    that frame (their box was lost) falls back to the distance on the pitch (not a touch:
    `touched` False)."""
    team_of: dict[int, int] = {}
    for p, tm in zip(players["player_track"], players["team"], strict=True):
        if np.isfinite(p):
            team_of.setdefault(int(p), int(tm))
    pframe = players["frame"].astype(np.int64)
    rows_at: dict[int, list[int]] = {}
    for r, f in enumerate(pframe.tolist()):
        if np.isfinite(players["player_track"][r]):
            rows_at.setdefault(int(f), []).append(r)
    skeletons = poses.by_frame()
    has_skeleton = {(int(f), int(p)) for f, p in zip(poses.frame, poses.player, strict=True)}
    pxy = np.column_stack([players["x_m"], players["y_m"]])

    measured = np.flatnonzero(ball["filled"] == 0)
    mf = ball["frame"].astype(np.int64)[measured]
    mpx = np.column_stack([ball["x_px"], ball["y_px"]])[measured]
    frames = ball["frame"].astype(np.int64)
    bpx = np.column_stack([ball["x_px"], ball["y_px"]])
    bxy = np.column_stack([ball["x_m"], ball["y_m"]])
    k = cfg.touch_frames

    def velocity(a: int, b: int) -> FloatArray | None:
        """Image velocity between measured rows a < b, if close enough in time."""
        if a < 0 or b >= len(mf) or b <= a or int(mf[b] - mf[a]) > 2 * k:
            return None
        v: FloatArray = (mpx[b] - mpx[a]) / int(mf[b] - mf[a])
        return v

    who = np.full(len(ball), -1, dtype=np.int64)
    touched = np.zeros(len(ball), dtype=bool)
    for i, f in enumerate(frames.tolist()):
        if not np.isfinite(bpx[i]).all():
            continue
        best, holder, height = cfg.touch_body, -1, 1.0
        for row in skeletons.get(int(f), []):
            d = poses.nearest(row, bpx[i], ANKLES, cfg.keypoint_conf)
            if d < best:
                best, holder = d, int(poses.player[row])
                height = float(poses.box[row, 3] - poses.box[row, 1])
        if holder >= 0:
            # measured rows around: the row itself, or those either side of a gap the
            # ball was hidden in (often by the foot that touched it)
            lo = int(np.searchsorted(mf, f, side="right")) - 1
            hi = int(np.searchsorted(mf, f, side="left"))
            before = velocity(lo - k, lo)
            after = velocity(hi, hi + k)
            speeds = [float(np.linalg.norm(v)) / height for v in (before, after) if v is not None]
            slow = not speeds or min(speeds) < cfg.slow_body
            turn = (
                before is not None
                and after is not None
                and float(np.linalg.norm(after - before)) / height > cfg.turn_body
            )
            if not (slow or turn):
                holder = -1
            touched[i] = holder >= 0
        if holder < 0 and ball["filled"][i] == 0 and np.isfinite(bxy[i]).all():
            near, best_m = -1, cfg.control_m
            for r in rows_at.get(int(f), []):
                d_m = float(np.hypot(*(pxy[r] - bxy[i])))
                if d_m < best_m:
                    near, best_m = int(players["player_track"][r]), d_m
            if near >= 0 and (int(f), near) not in has_skeleton:
                holder = near
        who[i] = holder
    team = np.array([team_of.get(int(p), NO_TEAM) for p in who], dtype=np.int64)
    return who, team, touched


def _merge(items: list[Possession], cfg: EventConfig) -> list[Possession]:
    merged: list[Possession] = []
    for p in items:
        last = merged[-1] if merged else None
        if (
            last is not None
            and last.player == p.player
            and p.start_s - last.end_s <= cfg.merge_gap_s
        ):
            merged[-1] = Possession(
                p.player, p.team, last.start_s, p.end_s, last.start_xy, p.end_xy
            )
        else:
            merged.append(p)
    return merged


def _settle_duels(poss: list[Possession], cfg: EventConfig) -> list[Possession]:
    """A duel as one change of possession, or none. Two opponents fighting for the ball
    pass it back and forth several times in a second (sample 20261117, sixth chapter:
    three duels read as two tackles each, 0.3-0.4s apart). Possessions of opposite teams
    following each other within `duel_s` and `duel_m` are one duel: only its first
    holder and the one who came out of it with the ball remain."""
    out: list[Possession] = []
    k = 0
    while k < len(poss):
        j = k
        while j + 1 < len(poss):
            a, b = poss[j], poss[j + 1]
            close = float(np.linalg.norm(b.start_xy - a.end_xy)) < cfg.duel_m
            if b.team == a.team or b.start_s - a.end_s > cfg.duel_s or not close:
                break
            j += 1
        first, last = poss[k], poss[j]
        if j == k:
            out.append(first)
        elif last.player == first.player:
            out.append(
                Possession(
                    first.player, first.team, first.start_s, last.end_s, first.start_xy, last.end_xy
                )
            )
        else:
            out += [first, last]
        k = j + 1
    return _merge(out, cfg)


def keeper_teams(poss: list[Possession]) -> dict[int, int]:
    """Each goalkeeper's team: the bib team that gets the ball from them most often.
    Two keepers are on different teams: the split that most of both their balls go to
    their own side (a keeper who mostly kicks it long to the other team still gets one)."""
    counts: dict[int, dict[int, int]] = {}
    for a, b in itertools.pairwise(poss):
        if a.team == NO_TEAM and b.team >= 0:
            counts.setdefault(a.player, {}).setdefault(b.team, 0)
            counts[a.player][b.team] += 1
    if len(counts) == 2:
        (k1, c1), (k2, c2) = counts.items()
        straight = c1.get(0, 0) + c2.get(1, 0)
        crossed = c1.get(1, 0) + c2.get(0, 0)
        return {k1: 0, k2: 1} if straight >= crossed else {k1: 1, k2: 0}
    return {k: max(c, key=lambda t: c[t]) for k, c in counts.items() if c}


def goal_sides(
    players: TrackTable, keepers: dict[int, int], pitch: PitchTemplate
) -> dict[int, float]:
    """x of the goal each bib team defends (where its keeper stands on average)."""
    sides: dict[int, float] = {}
    for keeper, team in keepers.items():
        rows = players["player_track"] == keeper
        mean_x = float(np.nanmean(players["x_m"][rows])) if rows.any() else np.nan
        if np.isfinite(mean_x):
            sides[team] = 0.0 if mean_x < pitch.length_m / 2 else pitch.length_m
    if len(sides) == 1:  # the other team defends the other end
        ((team, x),) = sides.items()
        others = {int(t) for t in np.unique(players["team"]) if t >= 0} - {team}
        for o in others:
            sides[o] = pitch.length_m - x
    return sides


def detect_events(
    players: TrackTable,
    ball: TrackTable,
    pitch: PitchTemplate,
    cfg: EventConfig | None = None,
    poses: Poses | None = None,
) -> MatchEvents:
    cfg = cfg or EventConfig()
    poss = possessions(players, ball, cfg, poses)
    # A keeper has the ball in their hands, not at their feet: their team from who gets
    # it from them by distance (sample 20261117, fifth chapter: by touches, 4 balls
    # against 3 swapped the two keepers and moved a goal).
    keepers = keeper_teams(poss if poses is None else possessions(players, ball, cfg))
    poss = [
        Possession(
            p.player, keepers.get(p.player, p.team), p.start_s, p.end_s, p.start_xy, p.end_xy
        )
        if p.team == NO_TEAM
        else p
        for p in poss
    ]
    poss = _settle_duels(poss, cfg)
    own_goal_x = goal_sides(players, keepers, pitch)
    half_goal = (pitch.goal_width_m or DEFAULT_GOAL_WIDTH_M) / 2
    bt = ball["time_s"]
    bxy = np.column_stack([ball["x_m"], ball["y_m"]])
    events: list[Event] = []

    def between(t0: float, t1: float) -> FloatArray:
        rows = (bt > t0) & (bt < t1) & np.isfinite(bxy).all(axis=1)
        return bxy[rows]

    def in_goal(path: FloatArray) -> float | None:
        """x of the goal the ball went into, if it did."""
        for gx in (0.0, pitch.length_m):
            past = path[:, 0] <= -cfg.in_goal_m if gx == 0.0 else path[:, 0] >= gx + cfg.in_goal_m
            mouth = np.abs(path[:, 1] - pitch.width_m / 2) <= half_goal
            if (past & mouth).any():
                return gx
        return None

    def off_pitch(path: FloatArray) -> bool:
        x, y = path[:, 0], path[:, 1]
        m = cfg.out_m
        return bool(
            ((x < -m) | (x > pitch.length_m + m) | (y < -m) | (y > pitch.width_m + m)).any()
        )

    def over_end_line(t0: float, target: float) -> bool:
        """Within `wide_s`, the ball first left the pitch over the end line of `target`'s
        goal, not over a touchline."""
        path = between(t0, t0 + cfg.wide_s)
        x, y, m = path[:, 0], path[:, 1], cfg.out_m
        out = (x < -m) | (x > pitch.length_m + m) | (y < -m) | (y > pitch.width_m + m)
        if not out.any():
            return False
        first = path[int(np.argmax(out))]
        past = first[0] < -m if target == 0.0 else first[0] > target + m
        return bool(past and -m <= first[1] <= pitch.width_m + m)

    def kicked_fast(p: Possession) -> bool:
        rows = (bt > p.end_s) & (bt <= p.end_s + cfg.speed_window_s) & np.isfinite(bxy).all(axis=1)
        seen = bxy[rows]
        if len(seen) < 2:
            return False
        dt = float(bt[rows][-1] - bt[rows][0])
        return float(np.linalg.norm(seen[-1] - seen[0])) / max(dt, 1e-6) >= cfg.shot_speed_mps

    def aims_at_goal(p: Possession, path: FloatArray) -> bool:
        target = pitch.length_m - own_goal_x[p.team] if p.team in own_goal_x else None
        if target is None or len(path) == 0:
            return False
        if abs(target - p.end_xy[0]) > cfg.shot_max_m:
            return False
        rows = (bt > p.end_s) & (bt <= p.end_s + cfg.speed_window_s)
        seen = bxy[rows & np.isfinite(bxy).all(axis=1)]
        if len(seen) < 2:
            return False
        dt = bt[rows][-1] - bt[rows][0]
        v = (seen[-1] - seen[0]) / max(dt, 1e-6)
        if np.linalg.norm(v) < cfg.shot_speed_mps or np.sign(v[0]) != np.sign(target - seen[0][0]):
            return False
        y_at_line = seen[0][1] + v[1] * (target - seen[0][0]) / v[0]
        return bool(abs(y_at_line - pitch.width_m / 2) <= half_goal + cfg.shot_wide_m)

    for k, a in enumerate(poss):
        b = poss[k + 1] if k + 1 < len(poss) else None
        t_next = b.start_s if b is not None else a.end_s + 30.0
        path = between(a.end_s, t_next)
        if b is not None and b.player == a.player:
            continue
        x, y = float(a.end_xy[0]), float(a.end_xy[1])
        teammate = b is not None and b.team == a.team
        target = pitch.length_m - own_goal_x[a.team] if a.team in own_goal_x else None
        near_goal = target is not None and abs(target - a.end_xy[0]) <= cfg.shot_max_m
        saved = near_goal and b is not None and b.player in keepers and b.team != a.team
        wide = near_goal and target is not None and over_end_line(a.end_s, target)
        if not teammate and (saved or wide or aims_at_goal(a, path)):
            outcome = ON_TARGET if saved else OFF_TARGET
            events.append(Event(a.end_s, SHOT, outcome, a.player, a.team, None, x, y))
            continue
        if b is None:
            continue
        own = own_goal_x.get(a.team)
        if not teammate and own is not None and abs(own - x) <= cfg.clear_m and kicked_fast(a):
            events.append(Event(a.end_s, CLEARANCE, "", a.player, a.team, None, x, y))
        elif teammate:
            events.append(Event(a.end_s, PASS, COMPLETE, a.player, a.team, b.player, x, y))
        elif poses is not None and a.end_s - a.start_s < cfg.min_control_s:
            continue  # a lone touch to nobody of the team: a block, a poke, not a pass
        elif off_pitch(path):
            events.append(Event(a.end_s, PASS, MISSED, a.player, a.team, None, x, y))
        else:
            travel = float(np.linalg.norm(b.start_xy - a.end_xy))
            if travel >= cfg.duel_m:
                events.append(Event(a.end_s, PASS, MISSED, a.player, a.team, b.player, x, y))
            else:
                events.append(Event(b.start_s, TACKLE, WON, b.player, b.team, a.player, x, y))
    goal_times: set[float] = set()
    for rest_s, rest_end_s in kick_offs(ball, pitch, cfg):
        conceding = _kicking_off(poss, rest_s, rest_end_s, pitch, cfg)
        if conceding is None or conceding not in own_goal_x:
            continue
        target = own_goal_x[conceding]
        # The conceding side picking the ball out of the net is no touch in play; the
        # scorers' touches by the goal (a rebound) and touches anywhere else are.
        touches = np.array(
            [
                p.start_s
                for p in poss
                if p.team != conceding or abs(p.start_xy[0] - target) > cfg.net_m
            ]
        )
        scorers_touches = np.array([p.start_s for p in poss if p.team != conceding])
        goal_s = _goal_moment(ball, touches, scorers_touches, rest_s, target, cfg)
        if goal_s is None or goal_s in goal_times:
            continue  # a second rest on the spot before the same kick-off: one goal
        goal_times.add(goal_s)
        at = _scorer(poss, goal_s, conceding, cfg)
        if at is None:  # a goal all the same: the kick-off says so; who scored, not
            events = [e for e in events if not _dead(e, goal_s, rest_end_s)]
            team = 1 - conceding
            events.append(Event(goal_s, GOAL, GOAL, UNKNOWN, team, None, seen=False))
            continue
        scorer = poss[at]
        path = between(scorer.end_s, rest_s)
        seen = bool(len(path)) and in_goal(path) == target
        x, y = float(scorer.end_xy[0]), float(scorer.end_xy[1])
        # From the goal to the kick-off the ball is dead: no passes, no tackles.
        events = [e for e in events if not _dead_or_scored(e, scorer, goal_s, rest_end_s)]
        assist = _assist(poss, at)
        t = scorer.end_s
        events.append(Event(t, GOAL, GOAL, scorer.player, scorer.team, assist, x, y, seen))
        events.append(Event(t, SHOT, ON_TARGET, scorer.player, scorer.team, None, x, y, seen))
    return MatchEvents(poss, sorted(events, key=lambda e: e.time_s), keepers)


def kick_offs(
    ball: TrackTable, pitch: PitchTemplate, cfg: EventConfig
) -> list[tuple[float, float]]:
    """(start, end) of each time the ball rests on the centre spot, lying still for a
    while: a kick-off after a goal. One at the very start of the video is its own
    kick-off, not after a goal."""
    t = ball["time_s"]
    at = (np.abs(ball["x_m"] - pitch.length_m / 2) <= cfg.centre_m) & (
        np.abs(ball["y_m"] - pitch.width_m / 2) <= cfg.centre_m
    )
    out: list[tuple[float, float]] = []
    times = t[at].tolist()
    if times:
        start = last = times[0]
        for ti in times[1:]:
            if ti - last > cfg.kick_off_rest_s:
                if last - start >= cfg.kick_off_rest_s:
                    out.append((start, last))
                start = ti
            last = ti
        if last - start >= cfg.kick_off_rest_s:
            out.append((start, last))
    t0 = float(t.min()) if len(t) else 0.0
    return [
        (a, b)
        for a, b in out
        if a - t0 >= cfg.kick_off_after_s and _still_for(ball, a, b, cfg) >= cfg.still_s
    ]


def _still_for(ball: TrackTable, start_s: float, end_s: float, cfg: EventConfig) -> float:
    """The longest the ball, seen between the two times, stays within `still_m` of
    where it was: a ball set on the spot lies still; one dribbled across it does not."""
    t = ball["time_s"]
    m = (t >= start_s) & (t <= end_s) & (ball["filled"] == 0)
    t, x, y = t[m], ball["x_m"][m], ball["y_m"][m]
    best, j = 0.0, 0
    for i in range(len(t)):
        while np.hypot(x[j : i + 1] - x[i], y[j : i + 1] - y[i]).max() > cfg.still_m:
            j += 1
        best = max(best, float(t[i] - t[j]))
    return best


def _kicking_off(
    poss: list[Possession], rest_s: float, rest_end_s: float, pitch: PitchTemplate, cfg: EventConfig
) -> int | None:
    """The team that takes the kick-off at `rest_s` (the one that conceded): whoever
    stands at the ball on the spot (they may have carried it there), or else first
    touches it from the centre."""
    for p in poss:
        if p.start_s > rest_end_s + 5.0:
            break
        if p.team < 0 or p.end_s < rest_s - 1.0:
            continue
        on_spot = p.start_s <= rest_end_s and p.end_s >= rest_s
        near = abs(p.start_xy[0] - pitch.length_m / 2) <= cfg.centre_m * 2
        if on_spot or near:
            return p.team
    return None


def _goal_moment(
    ball: TrackTable,
    touches: FloatArray,
    scorers_touches: FloatArray,
    rest_s: float,
    target: float,
    cfg: EventConfig,
) -> float | None:
    """When the ball went in: the start of the last gap in sight (>= `goal_gap_s`)
    before the kick-off that began with the ball near the goal conceded. After a goal
    the ball is fetched from the net and brought back: seen moving away from it. Seen
    only by the net between two such gaps, it was being fetched: the earlier gap is the
    goal, wherever it was struck from, unless someone had the ball in play in between
    (`touches`: when such possessions began). Lost from sight on the goal line, then
    seen only coming away from it with no touch by the scorers, it was carried back to
    the centre: that earlier gap is the goal too, and none before it."""
    t = ball["time_s"]
    seen = (t < rest_s) & (t >= rest_s - cfg.scorer_window_s) & (ball["filled"] == 0)
    times = np.append(t[seen], rest_s)  # the gap may run up to the kick-off itself
    xs = np.append(ball["x_m"][seen], np.nan)
    gaps = np.flatnonzero(np.diff(times) >= cfg.goal_gap_s)
    near = np.abs(xs - target) <= cfg.shot_max_m
    dist = np.abs(xs - target)
    in_net = dist <= cfg.net_m
    found: int | None = None

    def none_between(when: FloatArray, a: int, b: int) -> bool:
        return not ((when > times[a]) & (when < times[b])).any()

    for g in gaps[::-1]:
        if found is None:
            found = int(g) if near[g] else None
            continue
        if dist[found] <= cfg.goal_line_m:
            break  # lost from sight on the goal line: in the net, no earlier
        since = dist[g + 1 : found + 1]
        fetched = in_net[g + 1 : found + 1].all() and none_between(touches, g, found)
        carried_back = (
            dist[g] <= cfg.goal_line_m
            and (since >= np.maximum.accumulate(since) - cfg.back_m).all()
            and none_between(scorers_touches, g, found)
        )
        if fetched or carried_back:
            found = int(g)  # the ball went in here
        else:
            break
    return None if found is None else float(times[found])


def _scorer(
    poss: list[Possession], goal_s: float | None, conceding: int, cfg: EventConfig
) -> int | None:
    """The last player to have had the ball before the goal, if of the scoring team.
    The conceding team's (or nobody's) means the scorer was not seen: None."""
    if goal_s is None:
        return None
    for k in range(len(poss) - 1, -1, -1):
        p = poss[k]
        if p.end_s > goal_s + 0.5 or p.team < 0:
            continue
        if p.end_s < goal_s - cfg.scorer_window_s:
            return None
        return k if p.team != conceding else None
    return None


def _dead(e: Event, goal_s: float, rest_end_s: float) -> bool:
    return e.kind in (PASS, TACKLE) and goal_s - 0.5 <= e.time_s <= rest_end_s


def _dead_or_scored(e: Event, scorer: Possession, goal_s: float, rest_end_s: float) -> bool:
    if _dead(e, goal_s, rest_end_s):
        return True
    return e.kind == SHOT and e.player == scorer.player and abs(e.time_s - scorer.end_s) < 2.0


def _assist(poss: list[Possession], k: int) -> int | None:
    """The teammate whose pass started possession k (the scorer's), if one did."""
    if k == 0:
        return None
    before, scorer = poss[k - 1], poss[k]
    if before.team == scorer.team and before.player != scorer.player:
        return before.player
    return None


@dataclass(frozen=True, slots=True)
class EventCounts:
    passes_complete: int = 0
    passes_missed: int = 0
    shots_on: int = 0
    shots_off: int = 0
    goals: int = 0
    assists: int = 0
    tackles: int = 0
    dispossessed: int = 0  # tackled: the ball taken from them by an opponent


def count_events(events: list[Event]) -> dict[int, EventCounts]:
    """Per player: the totals of the report."""
    c: dict[int, dict[str, int]] = {}

    def add(player: int | None, key: str) -> None:
        if player is None or player == UNKNOWN:
            return
        c.setdefault(player, {}).setdefault(key, 0)
        c[player][key] += 1

    for e in events:
        if e.kind == PASS:
            add(e.player, "passes_complete" if e.outcome == COMPLETE else "passes_missed")
        elif e.kind == SHOT:
            add(e.player, "shots_on" if e.outcome == ON_TARGET else "shots_off")
        elif e.kind == GOAL and e.outcome == GOAL:
            add(e.player, "goals")
            add(e.other, "assists")
        elif e.kind == TACKLE:
            add(e.player, "tackles")
            add(e.other, "dispossessed")
    return {p: EventCounts(**v) for p, v in c.items()}


def team_goals(events: list[Event]) -> dict[int, int]:
    """Goals per team (own goals count for the other side's score as `team` says)."""
    out: dict[int, int] = {}
    for e in events:
        if e.kind == GOAL:
            out[e.team] = out.get(e.team, 0) + 1
    return out


def reviewed_events(events_csv: Path, review_json: Path) -> list[Event]:
    """A video's events with the corrections from checking them on video applied."""
    return apply_review(read_events(events_csv), load_review(review_json))


def renumber(
    events: list[Event], player_map: dict[int, int], team_map: dict[int, int], offset_s: float
) -> list[Event]:
    """One video's events on the day's clock, with the day's player ids and team numbers."""

    def player(p: int) -> int:
        return p if p == UNKNOWN else player_map.get(p, p)

    return [
        dataclasses.replace(
            e,
            time_s=e.time_s + offset_s,
            player=player(e.player),
            team=team_map.get(e.team, e.team),
            other=None if e.other is None else player(e.other),
        )
        for e in events
    ]


EVENT_COLUMNS = ("time_s", "kind", "outcome", "player", "team", "other", "x_m", "y_m", "seen")


def event_key(e: Event) -> str:
    """How a review names an event: time (0.1s), kind and player, e.g. '83.4 pass 480'."""
    return f"{e.time_s:.1f} {e.kind} {e.player}"


def write_events(path: Path, events: list[Event]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", *EVENT_COLUMNS])
        for e in events:
            other = "" if e.other is None else e.other
            writer.writerow(
                [
                    event_key(e),
                    f"{e.time_s:.2f}",
                    e.kind,
                    e.outcome,
                    e.player,
                    e.team,
                    other,
                    f"{e.x_m:.1f}",
                    f"{e.y_m:.1f}",
                    int(e.seen),
                ]
            )


def read_events(path: Path) -> list[Event]:
    with path.open(newline="") as f:
        return [_event(row) for row in csv.DictReader(f)]


def _event(row: dict[str, Any]) -> Event:
    other = row.get("other")
    return Event(
        float(row["time_s"]),
        str(row["kind"]),
        str(row["outcome"]),
        int(row["player"]),
        int(row["team"]),
        None if other in (None, "") else int(other),
        float(row.get("x_m", "nan") or "nan"),
        float(row.get("y_m", "nan") or "nan"),
        str(row.get("seen", "1") or "1") not in ("0", "False", "false"),
    )


def apply_review(events: list[Event], review: dict[str, Any]) -> list[Event]:
    """Corrections made by checking the events on video (`events_review.json`):
    {"drop": [key, ...], "set": {key: {field: value}}, "add": [{time_s, kind, ...}]}."""
    drop = set(review.get("drop", []))
    changes: dict[str, dict[str, Any]] = review.get("set", {})
    unknown = (drop | set(changes)) - {event_key(e) for e in events}
    if unknown:
        raise ValueError(f"events_review.json names events not found: {sorted(unknown)}")
    out = [
        dataclasses.replace(e, **changes.get(event_key(e), {}))
        for e in events
        if event_key(e) not in drop
    ]
    for extra in review.get("add", []):
        out.append(_event({"x_m": "nan", "y_m": "nan", **extra}))
    return sorted(out, key=lambda e: e.time_s)


def load_review(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data
