"""Who is this? Re-identify players against a gallery learned from the match itself.

Stitching compares fixed color histograms, which tell teammates apart only so well (ROC
AUC ~0.90 on the sample match): lighting changes across the pitch move a player's colors
as much as the difference between two teammates. But after stitching, the long chains
are a labelled photo album of every player in *this* match, seen from every side and in
every part of the pitch. Linear discriminant analysis on those crops learns which colors
separate these particular people and which only change with light and pose. On the
sample match, held-out 5s pieces of a player compared against the whole team:
AUC 0.96, nearest player right 95%, and 99.2% right when the nearest is clearly nearer
than the second (ratio >= 1.6).

Tried and dropped (same test): pooling per viewing side (front / back / left / right from
the running direction), nearest stored crop instead of the mean, matching crops from the
same part of the pitch. All stayed at AUC ~0.90: the colors, not the pooling, limit them.

Two uses, both after stitching:
- looking back: every piece of a long chain is checked against the gallery learned
  without it; a piece that clearly looks like another player is detached.
- reappearing players: a leftover fragment joins the gallery player it clearly looks
  like, if that player was not on the pitch at the same time and could have got there.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

import numpy as np

from pitch_eye.detection.detections import BoolArray, FloatArray, IntArray
from pitch_eye.tracking.appearance import RowSamples
from pitch_eye.tracking.stitch import StitchResult
from pitch_eye.tracking.table import TrackSummary, TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS, NO_TEAM, UNSURE_TEAM


@dataclass(frozen=True, slots=True)
class IdentityConfig:
    min_gallery_s: float = 30.0  # chains seen this long are the photo album
    min_crops: int = 6  # a piece / fragment needs this many clear crops to be judged
    min_training_crops: int = 30  # a player keeps this many crops when a piece is left out
    max_distance: float = 0.20  # 99th percentile of right matches was 0.19
    min_ratio: float = 1.6  # second-nearest / nearest player; 99.2% right on held-out
    shrinkage: float = 1e-3  # ridge on the within-player scatter (256 colour bins)
    max_speed_mps: float = 8.0
    slack_m: float = 3.0
    # Known from the match (no substitute came on before this time): every fragment seen
    # earlier is one of the players already on the pitch. Among those it could be (team,
    # not on the pitch then, reachable) it takes the nearest, under looser limits: right
    # 98.1% on held-out pieces at these values even with no elimination at all.
    no_new_players_before_s: float | None = None
    roster_max_distance: float = 0.25
    roster_min_ratio: float = 1.3  # only when more than one player is possible


@dataclass(frozen=True, slots=True)
class IdentityModel:
    projection: FloatArray  # (D, k) LDA directions on sqrt-histograms

    def embed(self, descriptors: FloatArray) -> FloatArray:
        """Mean embedding of a set of crops (histograms as in appearance.describe)."""
        return np.asarray(np.sqrt(descriptors) @ self.projection).mean(axis=0)


def fit_identity(
    descriptors: FloatArray, labels: IntArray, shrinkage: float = 1e-3
) -> IdentityModel | None:
    """LDA on crops labelled by player; None with fewer than two players."""
    classes = np.unique(labels)
    if len(classes) < 2:
        return None
    x = np.sqrt(descriptors)
    mean = x.mean(axis=0)
    within = np.zeros((x.shape[1], x.shape[1]))
    between = np.zeros_like(within)
    for c in classes:
        xc = x[labels == c]
        mc = xc.mean(axis=0)
        within += (xc - mc).T @ (xc - mc)
        between += len(xc) * np.outer(mc - mean, mc - mean)
    within /= len(x)
    within += shrinkage * np.trace(within) / len(within) * np.eye(len(within))
    values, vectors = np.linalg.eig(np.linalg.solve(within, between / len(x)))
    order = np.argsort(-np.real(values))[: len(classes) - 1]
    return IdentityModel(np.real(vectors[:, order]))


@dataclass(frozen=True, slots=True)
class Identification:
    kind: Literal["detached", "rejoined", "roster"]
    track_ids: list[int]  # the piece (detached) or the fragment's tracks (rejoined)
    from_player: int
    to_player: int  # detached: the player it looked like (it gets its own id)
    distance: float
    ratio: float  # second-nearest / nearest


@dataclass(frozen=True, slots=True)
class _Match:
    player: int
    distance: float
    ratio: float


def _nearest(
    model: IdentityModel,
    query: FloatArray,
    centers: dict[int, FloatArray],
    *,
    allow_single: bool = False,
) -> _Match | None:
    if not centers or (len(centers) < 2 and not allow_single):
        return None  # nothing to be "clearly nearer" than
    z = model.embed(query)
    dist = {p: float(np.linalg.norm(z - c)) for p, c in centers.items()}
    order = sorted(dist, key=dist.__getitem__)
    first = dist[order[0]]
    second = dist[order[1]] if len(order) > 1 else float("inf")
    return _Match(order[0], first, second / max(first, 1e-9))


def _confident(match: _Match | None, cfg: IdentityConfig) -> bool:
    return match is not None and match.distance <= cfg.max_distance and match.ratio >= cfg.min_ratio


def _same_team(team: int, gallery_team: dict[int, int]) -> list[int]:
    if team == UNSURE_TEAM:
        return [p for p, t in gallery_team.items() if t in BIB_TEAMS]
    return [p for p, t in gallery_team.items() if t == team]


class _Album:
    """Sampled crops with the player each belongs to (after stitching)."""

    def __init__(self, samples: RowSamples, table: TrackTable) -> None:
        self.samples = samples
        self.track = table["track_id"].astype(np.int64)[samples.rows]

    def crops_of(self, tracks: list[int]) -> BoolArray:
        return np.isin(self.track, tracks)

    def labels(self, player_track: dict[int, int]) -> IntArray:
        return np.array([player_track.get(int(t), -1) for t in self.track], dtype=np.int64)


def refine_with_gallery(
    result: StitchResult,
    summaries: dict[int, TrackSummary],
    table: TrackTable,
    samples: RowSamples,
    cfg: IdentityConfig | None = None,
) -> tuple[StitchResult, list[Identification]]:
    """Look back at every long chain, then re-identify leftover fragments (see module doc)."""
    cfg = cfg or IdentityConfig()
    album = _Album(samples, table)
    player_track = dict(result.player_track)
    team = dict(result.team)
    found: list[Identification] = []

    def members(player: int) -> list[int]:
        return [t for t, p in player_track.items() if p == player]

    def gallery() -> dict[int, int]:
        seen: dict[int, float] = {}
        for t, p in player_track.items():
            seen[p] = seen.get(p, 0.0) + summaries[t].duration_s
        return {
            p: team[p]
            for p, s in seen.items()
            if s >= cfg.min_gallery_s and (team[p] in BIB_TEAMS or team[p] == NO_TEAM)
        }

    def centers(
        model: IdentityModel, use: BoolArray, labels: IntArray, players: list[int]
    ) -> dict[int, FloatArray]:
        out: dict[int, FloatArray] = {}
        for p in players:
            rows = use & (labels == p)
            if rows.any():
                out[p] = model.embed(album.samples.descriptors[rows])
        return out

    # Looking back: each piece of a long chain against the album learned without it.
    album_team = gallery()
    labels = album.labels(player_track)
    in_album = np.isin(labels, list(album_team))
    for player in sorted(album_team):
        for tid in sorted(members(player)):
            piece = album.crops_of([tid])
            own_left = in_album & (labels == player) & ~piece
            if piece.sum() < cfg.min_crops or own_left.sum() < cfg.min_training_crops:
                continue
            train = in_album & ~piece
            model = fit_identity(album.samples.descriptors[train], labels[train], cfg.shrinkage)
            if model is None:
                continue
            match = _nearest(
                model,
                album.samples.descriptors[piece],
                centers(model, train, labels, _same_team(album_team[player], album_team)),
            )
            if _confident(match, cfg) and match is not None and match.player != player:
                player_track[tid] = tid  # its own id: a fragment, judged again below
                team[tid] = team[player]
                found.append(
                    Identification(
                        "detached", [tid], player, match.player, match.distance, match.ratio
                    )
                )

    def _by_elimination(
        model: IdentityModel,
        query: FloatArray,
        pieces: list[TrackSummary],
        fragment: int,
        team: dict[int, int],
        candidates: list[int],
    ) -> _Match | None:
        """With no substitute yet, the fragment is one of the players who could be there."""
        closed = cfg.no_new_players_before_s
        if closed is None or min(s.start_s for s in pieces) >= closed:
            return None
        if team[fragment] == UNSURE_TEAM:
            return None  # boxes of unknown kit were boxes around two players
        possible = [
            p for p in candidates if _fits_in([summaries[t] for t in members(p)], pieces, cfg)
        ]
        overall = _nearest(
            model, query, centers(model, in_album, labels, candidates), allow_single=True
        )
        if overall is None or overall.player not in possible:
            return None  # looks most like someone on the pitch at the time: not forced
        match = _nearest(
            model, query, centers(model, in_album, labels, possible), allow_single=True
        )
        if match is None or match.distance > cfg.roster_max_distance:
            return None
        return match if match.ratio >= cfg.roster_min_ratio else None

    # Reappearing players: leftover fragments against the album.
    album_team = gallery()
    labels = album.labels(player_track)
    in_album = np.isin(labels, list(album_team))
    model = fit_identity(album.samples.descriptors[in_album], labels[in_album], cfg.shrinkage)
    if model is not None:
        for fragment in sorted(set(player_track.values()) - set(album_team)):
            tracks = members(fragment)
            crops = album.crops_of(tracks)
            if crops.sum() < cfg.min_crops:
                continue
            query = album.samples.descriptors[crops]
            pieces = [summaries[t] for t in tracks]
            candidates = _same_team(team[fragment], album_team)
            match = _nearest(model, query, centers(model, in_album, labels, candidates))
            kind: Literal["rejoined", "roster"] = "rejoined"
            if not (
                _confident(match, cfg)
                and match is not None
                and _fits_in([summaries[t] for t in members(match.player)], pieces, cfg)
            ):
                match = _by_elimination(model, query, pieces, fragment, team, candidates)
                kind = "roster"
            if match is None:
                continue
            for t in tracks:
                player_track[t] = match.player
            team.pop(fragment, None)
            found.append(
                Identification(
                    kind, sorted(tracks), fragment, match.player, match.distance, match.ratio
                )
            )

    kept = set(player_track.values())
    refined = dataclasses.replace(
        result, player_track=player_track, team={p: t for p, t in team.items() if p in kept}
    )
    return refined, found


def _fits_in(player: list[TrackSummary], fragment: list[TrackSummary], cfg: IdentityConfig) -> bool:
    """The fragment fits a gap in the player's timeline and the player could run to it."""
    start = min(s.start_s for s in fragment)
    end = max(s.end_s for s in fragment)
    if any(s.start_s < end and s.end_s > start for s in player):
        return False  # on the pitch at the same time: another person
    first = min(fragment, key=lambda s: s.start_s)
    last = max(fragment, key=lambda s: s.end_s)
    before = [s for s in player if s.end_s <= start]
    after = [s for s in player if s.start_s >= end]
    if before:
        prev = max(before, key=lambda s: s.end_s)
        if not _reachable(prev.last_xy, first.first_xy, first.start_s - prev.end_s, cfg):
            return False
    if after:
        nxt = min(after, key=lambda s: s.start_s)
        if not _reachable(last.last_xy, nxt.first_xy, nxt.start_s - last.end_s, cfg):
            return False
    return True


def _reachable(a: FloatArray, b: FloatArray, gap_s: float, cfg: IdentityConfig) -> bool:
    moved = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    if np.isnan(moved):
        return True  # position unknown on one side: time alone decides
    return moved <= cfg.max_speed_mps * max(gap_s, 0.0) + cfg.slack_m
