"""Drop junk and sideline tracks, then join fragments that belong to the same player.

Joining happens in tiers, from short gaps to long ones, and the longer the gap the more
the appearance (inner shirt, shorts, socks, shoes: see `appearance.py`) must agree:

- short gap (<= 3s): the player must be able to run there; appearance only vetoes a
  clearly different person (a fast substitution in the same bib).
- medium gap (<= 10s): reachable, and appearance must match.
- long gap (a player off for water, then back): appearance must match closely AND beat
  every other candidate by a margin. With no appearance (too few clear crops), never.

Thresholds come from one real match: same player (start vs end of a long track) against
teammates on the pitch at the same time. A wrong join merges two people's stats, which is
worse than a missed one (manual naming can still join it), so long gaps are strict.

Each tier is a best-first one-to-one matching (most certain link first), on chains built
by the previous tiers, so a chain's appearance pools all of its fragments. Finished
chains are then reviewed as a whole (see `stitch_tracks`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pitch_eye.calibration.pitch import DEFAULT_PITCH, PitchTemplate
from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.appearance import distance as appearance_distance
from pitch_eye.tracking.table import TrackSummary
from pitch_eye.tracking.teams import NO_TEAM, UNSURE_TEAM, joined_team

_INVALID = 1e9


@dataclass(frozen=True, slots=True)
class GapTier:
    name: str
    max_gap_s: float | None  # None: no limit
    max_appearance: float  # join only if appearance distance <= this
    needs_appearance: bool  # if False, a fragment with unknown appearance may still join
    margin: float = 0.0  # the match must beat other candidates by this much


DEFAULT_TIERS = (
    GapTier("short", 3.0, 0.45, needs_appearance=False),
    GapTier("medium", 10.0, 0.30, needs_appearance=True),
    GapTier("long", None, 0.22, needs_appearance=True, margin=0.03),
)


@dataclass(frozen=True, slots=True)
class StitchConfig:
    min_track_s: float = 1.0  # shorter tracks are junk (flicker, false positives)
    min_mean_conf: float = 0.5
    # A short track the detector is unsure of was, on the sample match, a box around two
    # players at once (a yellow and a red bib in one box). Joining it hands one player's id
    # to the other. Real short tracks there (a player behind the goal net) scored >= 0.65.
    short_track_s: float = 3.0
    min_short_conf: float = 0.6
    min_inside_fraction: float = 0.5  # mostly outside the lines: sideline, not a player
    max_speed_mps: float = 8.0  # fast sprint; bounds how far a player can move in a gap
    slack_m: float = 3.0  # foot-point noise: box jitter, feet hidden by the goal net
    tiers: tuple[GapTier, ...] = DEFAULT_TIERS
    # Nobody leaves the game in the middle of the pitch: substitutions and water breaks
    # happen at a line. A player lost AND found this far inside every line, within this
    # gap, is taken to be the same person whatever the appearance says (a player turning
    # his back to the camera looked "different" on a real match); appearance then only
    # ranks the candidates.
    interior_margin_m: float = 2.0
    interior_max_gap_s: float = 10.0
    # Review (looking back): after stitching, every link is checked against the WHOLE
    # chain: appearance pooled over everything before the link vs everything after it.
    # On the sample match same-player links measured up to 0.35 this way (one up to 0.38
    # too blurred to judge); the wrong ones, made by position alone in a crowd, 0.48-0.50.
    review_max_distance: float = 0.42
    review_rounds: int = 5
    # A track of unknown team AND unknown appearance (typically a box around two players
    # at once) is joined only when nothing else is possible: right where and when the
    # other ended. On the sample match one such box, 1.4s after a yellow player was lost,
    # was half a red player.
    blind_max_gap_s: float = 1.0
    blind_max_distance_m: float = 2.0
    pitch: PitchTemplate = DEFAULT_PITCH


@dataclass(frozen=True, slots=True)
class Link:
    from_track: int
    to_track: int
    gap_s: float
    distance_m: float
    appearance: float | None  # None: unknown for one side
    tier: str
    interior: bool = False  # lost and found inside the pitch: appearance did not gate it


@dataclass(frozen=True, slots=True)
class Review:
    """A link undone because the chain before and after it are not the same person."""

    from_track: int
    to_track: int
    distance: float  # pooled appearance before vs after the link
    tracks_before: int  # tracks with an appearance on each side
    tracks_after: int


@dataclass(frozen=True, slots=True)
class StitchResult:
    player_track: dict[int, int]  # kept track_id -> stitched id (first track of its chain)
    team: dict[int, int]  # stitched id -> team of the chain (UNSURE_TEAM: never resolved)
    junk: list[int]
    sideline: list[int]
    links: list[Link]
    reviewed: list[Review] = field(default_factory=list)  # links undone by looking back


@dataclass(slots=True)
class _Chain:
    members: list[TrackSummary]
    team: int
    appearances: list[FloatArray] = field(default_factory=list)

    @property
    def head(self) -> TrackSummary:
        return self.members[0]

    @property
    def tail(self) -> TrackSummary:
        return self.members[-1]

    @property
    def appearance(self) -> FloatArray | None:
        return np.mean(self.appearances, axis=0) if self.appearances else None


def is_junk(s: TrackSummary, cfg: StitchConfig) -> bool:
    if s.duration_s < cfg.min_track_s or s.mean_conf < cfg.min_mean_conf:
        return True
    return s.duration_s <= cfg.short_track_s and s.mean_conf < cfg.min_short_conf


def is_sideline(s: TrackSummary, cfg: StitchConfig) -> bool:
    return s.inside_fraction < cfg.min_inside_fraction


def stitch_tracks(
    summaries: dict[int, TrackSummary],
    teams: dict[int, int],
    cfg: StitchConfig | None = None,
    appearance: dict[int, FloatArray] | None = None,
) -> StitchResult:
    """Join fragments into players, then look back over every finished chain.

    Each link was decided from the two ends it joins. Once chains are built, each link is
    checked again with everything known about the chain before and after it. A link where
    the two sides are clearly different people is undone and forbidden, and the tracks
    are stitched again, until no link is undone.
    """
    cfg = cfg or StitchConfig()
    appearance = appearance or {}
    forbidden: set[tuple[int, int]] = set()
    reviewed: list[Review] = []
    result = _stitch_once(summaries, teams, cfg, appearance, frozenset())
    for _ in range(cfg.review_rounds):
        undo = review_chains(result, summaries, appearance, cfg)
        undo = [r for r in undo if (r.from_track, r.to_track) not in forbidden]
        if not undo:
            break
        reviewed.extend(undo)
        forbidden.update((r.from_track, r.to_track) for r in undo)
        result = _stitch_once(summaries, teams, cfg, appearance, frozenset(forbidden))
    return StitchResult(
        player_track=result.player_track,
        team=result.team,
        junk=result.junk,
        sideline=result.sideline,
        links=result.links,
        reviewed=reviewed,
    )


def review_chains(
    result: StitchResult,
    summaries: dict[int, TrackSummary],
    appearance: dict[int, FloatArray],
    cfg: StitchConfig,
) -> list[Review]:
    """Links whose chain, before vs after, looks like two different people.

    Per chain the worst link is taken first, and each side is then reviewed on its own:
    one wrong link makes every later link of the chain look wrong too, since its "before"
    side then holds two people.
    """
    members: dict[int, list[int]] = {}
    for tid, player in result.player_track.items():
        members.setdefault(player, []).append(tid)
    link_app = {(lk.from_track, lk.to_track): lk.appearance for lk in result.links}
    found: list[Review] = []
    pending = [sorted(m, key=lambda t: summaries[t].start_s) for m in members.values()]
    while pending:
        chain = pending.pop()
        worst: tuple[float, float, int] | None = None
        best_review: Review | None = None
        for i in range(len(chain) - 1):
            before = [appearance[t] for t in chain[: i + 1] if t in appearance]
            after = [appearance[t] for t in chain[i + 1 :] if t in appearance]
            if not before or not after:
                continue
            d = appearance_distance(np.mean(before, axis=0), np.mean(after, axis=0))
            # Ties (no appearance between two links): undo the link with the worst own
            # evidence (its ends' appearance; unknown counts as worse than any known).
            own = link_app.get((chain[i], chain[i + 1]))
            key = (round(d, 6), 1.0 if own is None else own, i)
            if worst is None or key > worst:
                worst = key
                best_review = Review(chain[i], chain[i + 1], d, len(before), len(after))
        if best_review is None or best_review.distance <= cfg.review_max_distance:
            continue
        found.append(best_review)
        cut = chain.index(best_review.to_track)
        pending.extend([chain[:cut], chain[cut:]])
    return found


def _stitch_once(
    summaries: dict[int, TrackSummary],
    teams: dict[int, int],
    cfg: StitchConfig,
    appearance: dict[int, FloatArray],
    forbidden: frozenset[tuple[int, int]],
) -> StitchResult:
    junk = sorted(tid for tid, s in summaries.items() if is_junk(s, cfg))
    sideline = sorted(
        tid for tid, s in summaries.items() if tid not in junk and is_sideline(s, cfg)
    )
    dropped = set(junk) | set(sideline)
    chains = [
        _Chain(
            members=[s],
            team=teams.get(tid, NO_TEAM),
            appearances=[appearance[tid]] if tid in appearance else [],
        )
        for tid, s in sorted(summaries.items(), key=lambda kv: kv[1].start_s)
        if tid not in dropped
    ]

    links: list[Link] = []
    for tier in cfg.tiers:
        chains, new_links = _join_tier(chains, tier, cfg, forbidden)
        links.extend(new_links)

    player_track = {s.track_id: c.head.track_id for c in chains for s in c.members}
    team = {c.head.track_id: c.team for c in chains}
    return StitchResult(
        player_track=player_track, team=team, junk=junk, sideline=sideline, links=links
    )


def _candidate(
    a: _Chain,
    b: _Chain,
    tier: GapTier,
    cfg: StitchConfig,
    forbidden: frozenset[tuple[int, int]] = frozenset(),
) -> tuple[float, Link] | None:
    """Cost and link for joining chain a's end to chain b's start, or None if not allowed."""
    if joined_team(a.team, b.team) is None:
        return None
    if (a.tail.track_id, b.head.track_id) in forbidden:
        return None
    gap = b.head.start_s - a.tail.end_s
    if gap <= 0 or (tier.max_gap_s is not None and gap > tier.max_gap_s):
        return None
    moved = float(np.linalg.norm(b.head.first_xy - a.tail.last_xy))
    reach = cfg.max_speed_mps * gap + cfg.slack_m
    if np.isnan(moved) or moved > reach:
        return None
    app_a, app_b = a.appearance, b.appearance
    dist = None if app_a is None or app_b is None else appearance_distance(app_a, app_b)
    blind = (a.team == UNSURE_TEAM and app_a is None) or (b.team == UNSURE_TEAM and app_b is None)
    if blind and (gap > cfg.blind_max_gap_s or moved > cfg.blind_max_distance_m):
        return None
    interior = (
        gap <= cfg.interior_max_gap_s
        and _inside(a.tail.last_xy, cfg)
        and _inside(b.head.first_xy, cfg)
    )
    if dist is None and tier.needs_appearance:
        # Inside the pitch, position may overrule an appearance that disagrees (a player
        # turning his back); it may not stand in for one never seen: a 10s blind join in
        # a crowd took a player's id to another on the sample match.
        return None
    if not interior and dist is not None and dist > tier.max_appearance:
        return None
    # Appearance dominates; position breaks ties (unknown appearance: neutral midpoint).
    cost = (dist if dist is not None else tier.max_appearance / 2) + 0.1 * moved / reach
    link = Link(a.tail.track_id, b.head.track_id, gap, moved, dist, tier.name, interior)
    return cost, link


def _inside(xy: FloatArray, cfg: StitchConfig) -> bool:
    m = cfg.interior_margin_m
    x, y = float(xy[0]), float(xy[1])
    return m <= x <= cfg.pitch.length_m - m and m <= y <= cfg.pitch.width_m - m


def _join_tier(
    chains: list[_Chain],
    tier: GapTier,
    cfg: StitchConfig,
    forbidden: frozenset[tuple[int, int]] = frozenset(),
) -> tuple[list[_Chain], list[Link]]:
    n = len(chains)
    if n < 2:
        return chains, []
    cost = np.full((n, n), _INVALID)
    found: dict[tuple[int, int], Link] = {}
    for i, a in enumerate(chains):
        for j, b in enumerate(chains):
            if i != j and (cand := _candidate(a, b, tier, cfg, forbidden)) is not None:
                cost[i, j], found[i, j] = cand

    # Best first: the most certain link is fixed before any other, and a weaker link is
    # only made if it competes with no better one. A global optimum (Hungarian) prefers
    # more links over better ones: on the sample match it traded a clear link (0.1s,
    # same spot, appearance 0.20) for two doubtful ones to link one more fragment.
    successor: dict[int, int] = {}
    taken: set[int] = set()
    for flat in np.argsort(cost, axis=None, kind="stable"):
        i, j = divmod(int(flat), n)
        if cost[i, j] >= _INVALID:
            break
        if i in successor or j in taken or not _clear_winner(found, i, j, tier.margin):
            continue
        successor[i] = j
        taken.add(j)

    # Follow each chain; an unsure link that would put both bib teams in one chain
    # (red -> unsure -> yellow, picked in the same round) is dropped.
    has_predecessor = set(successor.values())
    starts = [i for i in range(n) if i not in has_predecessor]
    merged: list[_Chain] = []
    links: list[Link] = []
    while starts:
        i = starts.pop()
        chain = _Chain(list(chains[i].members), chains[i].team, list(chains[i].appearances))
        node = i
        while (nxt := successor.get(node)) is not None:
            team = joined_team(chain.team, chains[nxt].team)
            if team is None:
                starts.append(nxt)
                break
            chain.team = team
            chain.members.extend(chains[nxt].members)
            chain.appearances.extend(chains[nxt].appearances)
            links.append(found[node, nxt])
            node = nxt
        merged.append(chain)
    merged.sort(key=lambda c: c.head.start_s)
    return merged, links


def _clear_winner(found: dict[tuple[int, int], Link], i: int, j: int, margin: float) -> bool:
    """Appearance of (i, j) beats every other candidate of chain i's end and j's start."""
    if margin <= 0:
        return True
    best = found[i, j].appearance
    if best is None:
        return False
    rivals = [
        link.appearance
        for (r, c), link in found.items()
        if (r == i) != (c == j) and link.appearance is not None
    ]
    return all(best + margin <= other for other in rivals)
