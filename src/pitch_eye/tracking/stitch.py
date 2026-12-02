"""Drop junk tracks and join track fragments that belong to the same player.

Conservative on purpose: only short gaps (default <= 3s) are joined. A substitution
(player leaves, teammate in the same bib comes on) takes longer, and joining across it
would merge two people's stats. Longer gaps are left to manual naming.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.tracking.table import TrackSummary
from pitch_eye.tracking.teams import NO_TEAM


@dataclass(frozen=True, slots=True)
class StitchConfig:
    min_track_s: float = 1.0  # shorter tracks are junk (flicker, false positives)
    min_mean_conf: float = 0.5
    max_gap_s: float = 3.0
    max_speed_mps: float = 8.0  # fast sprint; bounds how far a player can move in a gap
    slack_m: float = 2.0  # foot-point noise + box jitter


@dataclass(frozen=True, slots=True)
class Link:
    from_track: int
    to_track: int
    gap_s: float
    distance_m: float


@dataclass(frozen=True, slots=True)
class StitchResult:
    player_track: dict[int, int]  # kept track_id -> stitched id (first track of its chain)
    junk: list[int]
    links: list[Link]


def is_junk(s: TrackSummary, cfg: StitchConfig) -> bool:
    return s.duration_s < cfg.min_track_s or s.mean_conf < cfg.min_mean_conf


def stitch_tracks(
    summaries: dict[int, TrackSummary],
    teams: dict[int, int],
    cfg: StitchConfig | None = None,
) -> StitchResult:
    cfg = cfg or StitchConfig()
    junk = sorted(tid for tid, s in summaries.items() if is_junk(s, cfg))
    kept = {tid: s for tid, s in summaries.items() if tid not in junk}

    candidates: list[tuple[float, Link]] = []
    for a in kept.values():
        for b in kept.values():
            gap = b.start_s - a.end_s
            if a.track_id == b.track_id or not 0 < gap <= cfg.max_gap_s:
                continue
            if teams.get(a.track_id, NO_TEAM) != teams.get(b.track_id, NO_TEAM):
                continue
            distance = float(np.linalg.norm(b.first_xy - a.last_xy))
            reach = cfg.max_speed_mps * gap + cfg.slack_m
            if np.isnan(distance) or distance > reach:
                continue
            candidates.append((distance / reach, Link(a.track_id, b.track_id, gap, distance)))

    # Greedy one-to-one matching, most plausible links first.
    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    links: list[Link] = []
    for _, link in sorted(candidates, key=lambda c: (c[0], c[1].gap_s)):
        if link.from_track in successor or link.to_track in predecessor:
            continue
        successor[link.from_track] = link.to_track
        predecessor[link.to_track] = link.from_track
        links.append(link)

    player_track: dict[int, int] = {}
    for tid in sorted(kept):
        if tid in predecessor:
            continue  # handled from its chain head
        node: int | None = tid
        while node is not None:
            player_track[node] = tid
            node = successor.get(node)
    return StitchResult(player_track=player_track, junk=junk, links=links)
