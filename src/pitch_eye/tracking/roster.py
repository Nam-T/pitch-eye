"""Closed roster: when nobody comes on, every fragment is one of the players on the pitch.

Stitching joins two pieces only when it is sure, and an unsure fragment becomes a new id:
on a long, crowded match that leaves dozens of ids for 14 people. When the match says no
substitute came on before `until_s`, the number of people is known (6 bibs per team and
two goalkeepers), so the question changes from "are these two the same?" to "how do all
these pieces split into exactly K people?", which can be answered for all pieces at once.

Per group (team 0, team 1, goalkeepers) the pieces are nodes on a time line, and the K
players are K paths through them: a minimum-cost path cover, solved exactly as one
assignment problem (Hungarian). Every node gets one predecessor (a piece of the same
player that ended before it started, or the start of the match) and one successor (the
next piece, or the end); a node may instead point to itself, which drops it. The cost:

- time a player is not covered (`gap_rate` per second): so a long piece is worth keeping,
  and dropping a piece costs its length;
- running speed needed across a gap, relative to `max_speed_mps` (beyond it: impossible);
- appearance: distance between the pieces in the identity space learned from the match
  (`identity.fit_identity`), each piece seen through its own crops or, if it has too
  few, through the whole chain stitching put it in.

Pieces that fit no path (a box around two people, someone standing at the line next to
a player) are dropped rather than given a new id.

Substitutions (`cfg.subs`, team and time, known from the match) open the roster: each adds
one path that must end around that time (the player going off) and one that must start
around it (the player coming on), within `sub_window_s`. A player who came on at one
substitution and went off at a later one is a path from the first to the second.

The next video of the same match (GoPro chapters) starts where the last one ended: the
players on the pitch then (`cfg.carried`) start the paths of their group, from where and
looking like they were last seen, and those paths keep their ids from that video.

Their crops over the whole previous video (players who went off included) are a gallery of
known people: a piece that clearly looks like one of them (`known_max_distance` and
`known_min_ratio` nearer than the next, or a little further but far nearer than anyone
else: `known_far_*`) is labelled with them; in a team that takes on someone new, one far
from all of them (`new_min_distance`) is labelled as that newcomer. Joining two pieces
labelled differently, or starting a carried player's path (or a returning player's,
`Substitution.incoming`) on someone else's piece, costs `mismatch_cost`. Links
only compare neighbouring pieces, so without labels a path could drift from one player
to a look-alike teammate (sample 20261117, third chapter: two yellow players with red
shorts, and two with white sleeves, crossed at 15s and 316s).

Even with labels, a path can drift through pieces that have none (too few crops, or a
substitute nobody named): the cover only sees pairs. So the paths are then repaired
as wholes (`_repair`): a stretch of one path is swapped with the matching stretch of
another of its group whenever that lowers their total cost, what the cover pays for
each plus `mismatch_cost` for every labelled piece on the path of someone else (sample
20261117, fourth chapter: two yellow players exchanged through a 10s piece with no
crops). Tails take their ends along, so who went off at a substitution can change too
(sixth chapter: the cover sent the wrong yellow player off, through an unlabelled piece).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.appearance import RowSamples
from pitch_eye.tracking.identity import IdentityModel, fit_identity
from pitch_eye.tracking.stitch import StitchResult
from pitch_eye.tracking.table import TrackSummary, TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS, NO_TEAM, UNSURE_TEAM

_FORBIDDEN = 1e6
NEW_PLAYER = -(10**9)  # gallery label: looks like none of the previous video's players
# The time given for a substitution is approximate (sample 20261117: the player came on
# ~9s before it), and a player going off is often lost under the camera earlier.
SUB_WINDOW_S = 15.0


@dataclass(frozen=True, slots=True)
class Substitution:
    team: int  # bib team (0 / 1)
    time_s: float  # when the player went off and the substitute came on
    incoming: int | None = None  # id of the player coming on, if they played before


@dataclass(frozen=True, slots=True)
class Carried:
    """A player on the pitch at the end of the previous video of the match."""

    player: int  # their id there, kept here
    group: int  # team in this video (bib teams are matched by colour), or NO_TEAM
    last_xy: FloatArray  # last measured position (m)
    last_seen_s: float  # when, on this video's clock (<= 0)
    descriptors: FloatArray  # appearance of their clear crops in that video, (n, D)
    on_pitch: bool = True  # at its end (else: went off; only in the gallery)


@dataclass(frozen=True, slots=True)
class RosterConfig:
    until_s: float  # the roster is known up to this time (`subs` are the only changes)
    team_size: int = 6  # bib players per team on the pitch
    no_bib_size: int = 2  # goalkeepers (no bib)
    gap_rate: float = 0.05  # cost per second a player is not covered
    # Nobody comes on or goes off: a player first seen later than the start, or last
    # seen before the end, was just not detected. Without this, two pieces of one
    # player cost the same in two free places as joined, and joining loses on looks.
    entry_cost: float = 1.0
    grace_s: float = 2.0
    max_speed_mps: float = 8.0
    slack_m: float = 3.0
    speed_weight: float = 0.2  # x (speed needed / max speed)
    appearance_weight: float = 1.0  # x distance in the identity space
    unknown_appearance: float = 0.15  # a piece with too few crops: a typical distance
    min_own_crops: int = 20  # below this a piece is seen through its whole chain
    min_chain_crops: int = 6
    min_gallery_s: float = 30.0  # chains this long train the identity space
    # The first and last box of a track are often cut (entering the frame, half hidden),
    # which moved an end by up to 4m on sample 20261117: ends are the median position
    # over this long, and the reach allows for the time that spans.
    end_window_s: float = 0.3
    # Two pieces of one player overlap when the tracker briefly had two boxes on them
    # (sample 20261117: up to 0.7s; a 38s piece was dropped for overlapping 0.1s). The
    # frames both cover keep the more confident box (`one_box_per_player`).
    max_overlap_s: float = 1.0
    # A white goalkeeper shirt reads "unsure" (pale, see split.VoteConfig); an unsure
    # chain this colourless competes for a goalkeeper place.
    max_pale_colored_fraction: float = 0.5
    subs: tuple[Substitution, ...] = ()
    sub_window_s: float = SUB_WINDOW_S
    carried: tuple[Carried, ...] = ()
    # Gallery labels (previous video's players). In 20261117's third chapter right pieces
    # were mostly 0.04-0.12 from their player; some (blur, light) 0.13-0.20 but still
    # >= 2.5x nearer than anyone else, while the newcomer was at most 2.2x.
    known_max_distance: float = 0.12
    known_min_ratio: float = 1.5
    known_far_max_distance: float = 0.20
    known_far_min_ratio: float = 2.5
    # ... and a piece of a team that takes on someone new (a substitution without
    # `incoming`), from its window on, this far from all of them is that newcomer
    # (0.23-0.37 there; returning players' blurred pieces reached 0.19).
    new_min_distance: float = 0.22
    mismatch_cost: float = 2.0
    # A long piece with no bib in a bib chain is a goalkeeper stitching joined to a player
    # (sample 20261117, fourth chapter: the white keeper's last 3 minutes, 0.14-0.22 of
    # its rows coloured; bib pieces of 60+ rows were >= 0.50, keepers <= 0.24).
    pale_piece_max_colored: float = 0.3
    pale_piece_min_rows: int = 60
    repair_rounds: int = 100


@dataclass(frozen=True, slots=True)
class RosterResult:
    result: StitchResult
    moved: dict[int, tuple[int, int]]  # track -> (old player, new player)
    dropped: list[int]  # tracks that fit no player
    groups: dict[int, int]  # group (team) -> number of pieces it solved
    # player -> their stints (from, to) on the pitch, in time order: from kick-off / to
    # `until_s` (-inf / inf) unless the player came on / went off at a substitution, then
    # first / last seen. A player who went off and came back on (`Substitution.incoming`)
    # has two.
    on_pitch: dict[int, list[tuple[float, float]]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Node:
    track: int
    start_s: float
    end_s: float
    first_xy: FloatArray
    last_xy: FloatArray
    embedding: FloatArray | None
    known: int | None = None  # clearly this player of the previous video, or NEW_PLAYER


def assign_roster(
    result: StitchResult,
    summaries: dict[int, TrackSummary],
    table: TrackTable,
    samples: RowSamples | None,
    cfg: RosterConfig,
) -> RosterResult:
    """Split every piece seen before `cfg.until_s` into exactly the players on the pitch."""
    player_track = dict(result.player_track)
    team = dict(result.team)
    model, crop_track, descriptors = identity_space(result, summaries, table, samples, cfg)

    def chain_of(track: int) -> list[int]:
        return [t for t, p in player_track.items() if p == player_track[track]]

    def embedding(track: int) -> FloatArray | None:
        if model is None or crop_track is None or descriptors is None:
            return None
        own = crop_track == track
        if own.sum() >= cfg.min_own_crops:
            return model.embed(descriptors[own])
        chain = np.isin(crop_track, chain_of(track))
        if chain.sum() >= cfg.min_chain_crops:
            return model.embed(descriptors[chain])
        return None

    labeller = gallery_space(cfg.carried)
    gallery: dict[int, tuple[int, FloatArray]] = {}  # player -> (group, centre)
    if labeller is not None:
        for c in cfg.carried:
            if len(c.descriptors) >= cfg.min_own_crops:
                gallery[c.player] = (c.group, labeller.embed(c.descriptors))

    # team -> earliest time someone new (not in the gallery) can be on the pitch
    newcomer_from: dict[int, float] = {}
    for sub in cfg.subs:
        if sub.incoming is None:
            t0 = sub.time_s - cfg.sub_window_s
            newcomer_from[sub.team] = min(newcomer_from.get(sub.team, t0), t0)

    def known(track: int, group: int) -> int | None:
        """The gallery player this piece clearly is (or NEW_PLAYER), from its own crops."""
        if labeller is None or crop_track is None or descriptors is None:
            return None
        own = crop_track == track
        if own.sum() < cfg.min_own_crops:
            return None
        e = labeller.embed(descriptors[own])
        dist = sorted(
            (float(np.linalg.norm(e - centre)), p)
            for p, (g, centre) in gallery.items()
            if g == group
        )
        if not dist:
            return None
        d1, nearest = dist[0]
        ratio = dist[1][0] / d1 if len(dist) > 1 and d1 > 0 else np.inf
        if (d1 <= cfg.known_max_distance and ratio >= cfg.known_min_ratio) or (
            d1 <= cfg.known_far_max_distance and ratio >= cfg.known_far_min_ratio
        ):
            return nearest
        # someone new comes on in the window: a piece that started before it is not them
        new_from = newcomer_from.get(group, np.inf)
        if d1 >= cfg.new_min_distance and summaries[track].start_s >= new_from:
            return NEW_PLAYER
        return None

    def group_of(track: int) -> int | None:
        t = team[player_track[track]]
        s = summaries[track]
        if (
            t in BIB_TEAMS
            and s.n_rows >= cfg.pale_piece_min_rows
            and s.colored_fraction <= cfg.pale_piece_max_colored
        ):
            return NO_TEAM
        if t in BIB_TEAMS or t == NO_TEAM:
            return t
        if t == UNSURE_TEAM and _colored_fraction(chain_of(track), summaries) <= (
            cfg.max_pale_colored_fraction
        ):
            return NO_TEAM
        return None

    ends = _robust_ends(table, cfg.end_window_s)
    groups: dict[int, list[_Node]] = {}
    unsure: list[int] = []  # boxes of no clear kit: around two players, nobody of its own
    for track in sorted(player_track):
        s = summaries[track]
        if s.start_s >= cfg.until_s:
            continue
        g = group_of(track)
        if g is None:
            unsure.append(track)
            continue
        first, last = ends.get(track, (s.first_xy, s.last_xy))
        groups.setdefault(g, []).append(
            _Node(track, s.start_s, s.end_s, first, last, embedding(track), known(track, g))
        )

    horizon = min(cfg.until_s, max(s.end_s for s in summaries.values()))
    moved: dict[int, tuple[int, int]] = {}
    dropped: list[int] = list(unsure)
    on_pitch: dict[int, list[tuple[float, float]]] = {}
    # Ids of the previous video belong to its players only.
    taken: set[int] = {c.player for c in cfg.carried}
    taken |= {s.incoming for s in cfg.subs if s.incoming is not None}
    fresh = max([*player_track, *player_track.values(), *taken], default=0) + 1
    for g, nodes in groups.items():
        size = cfg.no_bib_size if g == NO_TEAM else cfg.team_size
        subs = sorted((s for s in cfg.subs if s.team == g), key=lambda s: s.time_s)
        anchors = [
            _Node(
                -c.player,
                c.last_seen_s - 1.0,
                c.last_seen_s,
                c.last_xy,
                c.last_xy,
                model.embed(c.descriptors) if model is not None and len(c.descriptors) else None,
                c.player,
            )
            for c in cfg.carried
            if c.group == g and c.on_pitch
        ][:size]
        paths, left_out = _path_cover(nodes, size, horizon, cfg, subs, anchors)
        paths = _repair(paths, cfg)
        dropped += left_out
        for cover in paths:
            path, came_on, went_off = cover.nodes, cover.came_on, cover.went_off
            anchor, incoming = cover.anchor, cover.incoming
            if anchor is not None:
                new_id = -anchor.track
            elif incoming is not None:
                new_id = incoming  # a player coming back on keeps their id
            else:
                # The path keeps the id of the player most of it already was.
                seen: dict[int, float] = {}
                for n in path:
                    p = player_track[n.track]
                    seen[p] = seen.get(p, 0.0) + n.end_s - n.start_s
                new_id = next(
                    (p for p in sorted(seen, key=lambda p: -seen[p]) if p not in taken), fresh
                )
                if new_id == fresh:
                    fresh += 1
            taken.add(new_id)
            for n in path:
                old = player_track[n.track]
                if old != new_id:
                    moved[n.track] = (old, new_id)
                player_track[n.track] = new_id
            team[new_id] = g
            stint = (
                path[0].start_s if came_on else -np.inf,
                path[-1].end_s if went_off else np.inf,
            )
            on_pitch[new_id] = sorted([*on_pitch.get(new_id, []), stint])
    for track in dropped:
        player_track.pop(track, None)
    team = {p: t for p, t in team.items() if p in set(player_track.values())}
    new_result = StitchResult(
        player_track=player_track,
        team=team,
        junk=result.junk,
        sideline=result.sideline,
        links=result.links,
        reviewed=result.reviewed,
    )
    return RosterResult(
        new_result,
        moved,
        sorted(dropped),
        {g: len(n) for g, n in groups.items()},
        on_pitch,
    )


def _robust_ends(table: TrackTable, window_s: float) -> dict[int, tuple[FloatArray, FloatArray]]:
    """Median pitch position over the first and the last `window_s` of every track."""
    ids = table["track_id"].astype(np.int64)
    t = table["time_s"]
    xy = np.column_stack([table["x_m"], table["y_m"]])
    out: dict[int, tuple[FloatArray, FloatArray]] = {}
    order = np.lexsort((t, ids))
    bounds = np.flatnonzero(np.diff(ids[order])) + 1
    for rows in np.split(order, bounds):
        if len(rows) == 0:
            continue
        times, pos = t[rows], xy[rows]
        ok = np.isfinite(pos).all(axis=1)
        head = ok & (times <= times[0] + window_s)
        tail = ok & (times >= times[-1] - window_s)
        if head.any() and tail.any():
            out[int(ids[rows[0]])] = (np.median(pos[head], axis=0), np.median(pos[tail], axis=0))
    return out


def _colored_fraction(tracks: list[int], summaries: dict[int, TrackSummary]) -> float:
    rows = sum(summaries[t].n_rows for t in tracks)
    if rows == 0:
        return 1.0
    return sum(summaries[t].colored_fraction * summaries[t].n_rows for t in tracks) / rows


def identity_space(
    result: StitchResult,
    summaries: dict[int, TrackSummary],
    table: TrackTable,
    samples: RowSamples | None,
    cfg: RosterConfig,
) -> tuple[IdentityModel | None, np.ndarray | None, FloatArray | None]:
    """LDA learned on the long chains (the match's own photo album), and the track of
    every sampled crop."""
    if samples is None or len(samples.rows) == 0:
        return None, None, None
    crop_track = table["track_id"].astype(np.int64)[samples.rows]
    seen: dict[int, float] = {}
    for t, p in result.player_track.items():
        seen[p] = seen.get(p, 0.0) + summaries[t].duration_s
    gallery = {p for p, s in seen.items() if s >= cfg.min_gallery_s}
    labels = np.array(
        [
            result.player_track[int(t)]
            if int(t) in result.player_track and result.player_track[int(t)] in gallery
            else -1
            for t in crop_track
        ],
        dtype=np.int64,
    )
    train = labels >= 0
    model = fit_identity(samples.descriptors[train], labels[train]) if train.any() else None
    return model, crop_track, samples.descriptors


def gallery_space(carried: tuple[Carried, ...]) -> IdentityModel | None:
    """LDA learned on the previous video's players, to label pieces with them.

    Not the match's own space: this video's chains may still mix two look-alikes, and
    on sample 20261117's sixth chapter a space learned from them left the pieces of a
    yellow player in red shorts unlabelled (0.08-0.10 from them here, >= 3.8x nearer
    than anyone else). Links keep the match's space: it also knows the players who
    came on in this video, whom the previous one never saw (second chapter: two
    newcomers swapped when compared in this one)."""
    known = [c for c in carried if len(c.descriptors)]
    if len({c.player for c in known}) < 2:
        return None
    x = np.vstack([c.descriptors for c in known])
    y = np.concatenate([np.full(len(c.descriptors), c.player, dtype=np.int64) for c in known])
    return fit_identity(x, y)


@dataclass(frozen=True, slots=True)
class _End:
    """Where a path starts (a source) or ends (a sink)."""

    limit: float  # a source's pieces start after this; a sink's end before it
    free: float  # a source: pieces starting later leave time uncovered; a sink: earlier
    grace_s: float  # uncovered this long or less adds no entry cost
    sub: bool  # at a substitution (else kick-off / the end)
    player: int | None = None  # a source: id of the player coming on, if known


@dataclass(frozen=True, slots=True)
class _Path:
    """One player's pieces from the cover, between the ends it was given."""

    nodes: list[_Node]
    source: _End
    sink: _End
    anchor: _Node | None  # the player of the previous video it continues

    @property
    def came_on(self) -> bool:
        return self.source.sub

    @property
    def went_off(self) -> bool:
        return self.sink.sub

    @property
    def incoming(self) -> int | None:
        """Known id of the player who came on at its substitution."""
        return self.source.player

    @property
    def label(self) -> int | None:
        """Who the gallery should see on this path."""
        if self.anchor is not None:
            return -self.anchor.track
        if self.incoming is not None:
            return self.incoming
        return NEW_PLAYER if self.came_on else None


def _entry(uncovered: float, end: _End, cfg: RosterConfig) -> float:
    """Cost of a path leaving `uncovered` seconds at one of its ends."""
    late = max(0.0, uncovered)
    return cfg.gap_rate * late + (cfg.entry_cost if late > end.grace_s else 0.0)


def _path_cover(
    nodes: list[_Node],
    size: int,
    horizon: float,
    cfg: RosterConfig,
    subs: list[Substitution],
    anchors: list[_Node] | None = None,
) -> tuple[list[_Path], list[int]]:
    """Exactly `size + len(subs)` paths (some may be empty) covering the nodes; the rest
    dropped. A path: its nodes, whether it came on and whether it went off at a sub, the
    player of the previous video it continues (`anchors`: one per kick-off path), and the
    known id of the player who came on at its substitution."""
    anchors = anchors or []
    # A substitution's time is approximate: a player may go off / come on anywhere in
    # the window, uncovered time counts from the time given, with no entry cost inside.
    w = cfg.sub_window_s
    sources = [_End(-np.inf, 0.0, cfg.grace_s, False)] * size
    sources += [_End(s.time_s - w, s.time_s, w, True, s.incoming) for s in subs]
    sinks = [_End(np.inf, horizon, cfg.grace_s, False)] * size
    # A player going off is often lost well before (under the camera; sample 20261117,
    # sixth chapter: 31s): the time left is paid by the second, with no entry cost, so
    # the path does not reach for a teammate's piece to end nearer the time given.
    sinks += [_End(s.time_s + w, s.time_s, np.inf, True) for s in subs]
    n, m = len(nodes), len(sources)
    dim = n + m

    cost = np.full((dim, dim), _FORBIDDEN)
    for i, a in enumerate(nodes):
        cost[i, i] = 0.0  # drop: its uncovered time is paid by the path that skips it
        for k, sink in enumerate(sinks):
            if a.end_s <= sink.limit:
                cost[i, n + k] = _entry(sink.free - a.end_s, sink, cfg)
        for j, b in enumerate(nodes):
            if i != j:
                link = _link_cost(a, b, cfg)
                if link is not None:
                    cost[i, j] = link
    for k, source in enumerate(sources):
        anchor = anchors[k] if k < len(anchors) else None
        for j, b in enumerate(nodes):
            if b.start_s < source.limit:
                continue
            if anchor is None:
                cost[n + k, j] = _entry(b.start_s - source.free, source, cfg)
                if source.player is not None and b.known not in (None, source.player):
                    cost[n + k, j] += cfg.mismatch_cost  # a returning player's look
                continue
            # Continues a player of the previous video: a link (they were on the pitch, so
            # being first seen late is a gap, not an entry; sample 20261117: hidden 6s).
            gap = max(0.0, b.start_s - anchor.end_s)
            fit = _fit_cost(anchor, b, gap, cfg)
            if fit is not None:
                cost[n + k, j] = cfg.gap_rate * gap + fit
        for q, sink in enumerate(sinks):
            if source.limit < sink.limit:  # a player never seen
                cost[n + k, n + q] = cfg.gap_rate * max(0.0, sink.free - source.free) + (
                    2.0 * cfg.entry_cost
                )
    rows, cols = linear_sum_assignment(cost)
    if cost[rows, cols].max() >= _FORBIDDEN:
        raise ValueError("no roster fits these substitutions")
    nxt = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    paths: list[_Path] = []
    for k in range(m):
        path: list[_Node] = []
        j = nxt[n + k]
        while j < n:
            path.append(nodes[j])
            j = nxt[j]
        if path:
            anchor = anchors[k] if k < len(anchors) else None
            paths.append(_Path(path, sources[k], sinks[j - n], anchor))
    dropped = [nodes[i].track for i in range(n) if nxt[i] == i]
    return paths, dropped


def _path_cost(path: _Path, nodes: list[_Node], cfg: RosterConfig) -> float | None:
    """What the cover would pay for `nodes` between the ends of `path` (from its anchor or
    source, the links, to its sink), plus every labelled piece of someone else; None if
    impossible."""
    if not nodes:
        return None
    first, last = nodes[0], nodes[-1]
    if first.start_s < path.source.limit or last.end_s > path.sink.limit:
        return None
    if path.anchor is not None:
        gap = max(0.0, first.start_s - path.anchor.end_s)
        fit = _fit_cost(path.anchor, first, gap, cfg)
        if fit is None:
            return None
        cost = cfg.gap_rate * gap + fit
    else:
        cost = _entry(first.start_s - path.source.free, path.source, cfg)
    cost += _entry(path.sink.free - last.end_s, path.sink, cfg)
    for a, b in itertools.pairwise(nodes):
        link = _link_cost(a, b, cfg)
        if link is None:
            return None
        cost += link
    label = path.label
    if label is not None:
        cost += cfg.mismatch_cost * sum(n.known not in (None, label) for n in nodes)
    return cost


def _cuts(
    nodes: list[_Node], after: _Node | None, before: _Node | None, cfg: RosterConfig
) -> range:
    """Where `nodes` may be cut so that the part from the cut can follow `after` and the
    part up to it can precede `before` (None: nothing on that side)."""
    lo = 0
    if after is not None:
        t = after.end_s - cfg.max_overlap_s
        lo = next((i for i, n in enumerate(nodes) if n.start_s >= t), len(nodes))
    hi = len(nodes)
    if before is not None:
        t = before.start_s + cfg.max_overlap_s
        hi = next((i for i, n in enumerate(nodes) if n.end_s > t), len(nodes))
    return range(lo, max(lo, hi) + 1)


def _swaps(
    p: list[_Node], q: list[_Node], cfg: RosterConfig
) -> Iterator[tuple[int, int, int, int]]:
    """Stretches p[i:j] and q[k:m] over about the same time that may trade places. The
    two paths may be cut at different times, anywhere both still link up. j == len(p)
    is p's tail, traded for q's tail (m == len(q)); a stretch inside p never takes
    q's end."""
    for i in range(len(p)):
        for k in _cuts(q, p[i - 1] if i else None, p[i], cfg):
            for j in range(i + 1, len(p) + 1):
                if j == len(p):
                    yield i, j, k, len(q)
                    continue
                for m in _cuts(q, p[j - 1], p[j], cfg):
                    if k <= m < len(q):
                        yield i, j, k, m


def _repair(paths: list[_Path], cfg: RosterConfig) -> list[_Path]:
    """Swap stretches between paths while that lowers the total cost (see module doc).

    A stretch of path p trades places with the pieces of path q over about the same
    time (`_swaps`). Two tails take their sinks along: who went off at which
    substitution (or stayed on) moves with the pieces. Each path keeps its start (anchor
    or source), so its new first piece must still fit there."""
    paths = list(paths)
    if not any(n.known is not None for p in paths for n in p.nodes):
        return paths
    for _ in range(cfg.repair_rounds):
        best: tuple[float, int, int, _Path, _Path] | None = None
        for a, b in itertools.permutations(range(len(paths)), 2):
            p, q = paths[a], paths[b]
            now_p = _path_cost(p, p.nodes, cfg)
            now_q = _path_cost(q, q.nodes, cfg)
            if now_p is None or now_q is None:
                continue
            for i, j, k, m in _swaps(p.nodes, q.nodes, cfg):
                tail = j == len(p.nodes)
                new_p = _Path(
                    p.nodes[:i] + q.nodes[k:m] + p.nodes[j:],
                    p.source,
                    q.sink if tail else p.sink,
                    p.anchor,
                )
                new_q = _Path(
                    q.nodes[:k] + p.nodes[i:j] + q.nodes[m:],
                    q.source,
                    p.sink if tail else q.sink,
                    q.anchor,
                )
                cost_p = _path_cost(new_p, new_p.nodes, cfg)
                cost_q = _path_cost(new_q, new_q.nodes, cfg)
                if cost_p is None or cost_q is None:
                    continue
                gain = now_p + now_q - cost_p - cost_q
                if gain > 1e-6 and (best is None or gain > best[0]):
                    best = (gain, a, b, new_p, new_q)
        if best is None:
            break
        _, a, b, new_p, new_q = best
        paths[a], paths[b] = new_p, new_q
    return paths


def _link_cost(a: _Node, b: _Node, cfg: RosterConfig) -> float | None:
    """Cost of b being the next piece of a's player; None if impossible."""
    if b.start_s < a.end_s - cfg.max_overlap_s or b.start_s <= a.start_s or b.end_s <= a.end_s:
        return None
    gap = max(0.0, b.start_s - a.end_s)
    overlap = max(0.0, a.end_s - b.start_s)
    fit = _fit_cost(a, b, gap, cfg)
    if fit is None:
        return None
    return cfg.gap_rate * (gap + 2.0 * overlap) + fit  # time covered twice is not more


def _fit_cost(a: _Node, b: _Node, gap: float, cfg: RosterConfig) -> float | None:
    """Running speed needed from a's end to b's start, and how different they look."""
    cost = 0.0
    if a.known is not None and b.known is not None and a.known != b.known:
        cost += cfg.mismatch_cost  # the gallery says: two different people
    if np.isfinite(a.last_xy).all() and np.isfinite(b.first_xy).all():
        reach = cfg.max_speed_mps * (gap + 2.0 * cfg.end_window_s) + cfg.slack_m
        dist = float(np.linalg.norm(b.first_xy - a.last_xy))
        if dist > reach:
            return None
        cost += cfg.speed_weight * dist / reach
    if a.embedding is not None and b.embedding is not None:
        cost += cfg.appearance_weight * float(np.linalg.norm(a.embedding - b.embedding))
    else:
        cost += cfg.appearance_weight * cfg.unknown_appearance
    return cost


def one_box_per_player(table: TrackTable) -> tuple[TrackTable, int]:
    """Keep the most confident row where one player has two in a frame; rows removed."""
    player = table["player_track"].astype(np.int64)
    frame = table["frame"].astype(np.int64)
    order = np.lexsort((-table["confidence"], frame, player))
    keys = np.column_stack([player[order], frame[order]])
    first = np.ones(len(order), dtype=bool)
    first[1:] = (keys[1:] != keys[:-1]).any(axis=1)
    keep = np.zeros(len(table), dtype=bool)
    keep[order[first]] = True
    return table.filter(keep), int((~keep).sum())
