"""Cut tracks where the tracker jumped from one person to another (ID switch).

Every frame of a track whose torso is clearly colored votes for the nearer bib color.
Frames whose box touches another box abstain (the torso may be someone else's), and so
do frames with little color: "no bib" is not a vote, because a bib in shadow and a
keeper's blue kit both drift across the saturation threshold frame by frame.
The vote sequence is split into runs of one label; runs too short to trust are noise and
are dropped; wherever two remaining runs disagree, the track is cut between them and the
rest gets a new track id. Stitching then decides where each piece belongs.

Votes are read over the whole track, not only at moments when boxes touch: on a real
match the tracker jumped between players without the two boxes ever touching. Only
switches to the other team are cut; a jump from a keeper (no bib) to a player leaves
the track with the player's bib, which keeps it out of the keeper's chain.

Why bib votes and not the inner-shirt appearance: on the same match, the largest
before/after appearance change was the SAME player running from a lit into a dark part
of the pitch. Lighting moves the appearance more than a teammate does, so appearance
alone cannot cut a track safely. Switches between teammates are left to manual naming.
See docs/en/stitching.md.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from pitch_eye.detection.detections import FloatArray, IntArray
from pitch_eye.tracking.appearance import contact_rows
from pitch_eye.tracking.table import MIN_TORSO_SATURATION, TrackTable
from pitch_eye.tracking.teams import NO_TEAM, UNSURE_TEAM, TeamModel
from pitch_eye.tracking.tracker import NO_BIB_KIT, UNKNOWN_KIT, KitConfig, detection_kits

ABSTAIN = -2  # row with no usable bib evidence (touching another box, or too little color)


@dataclass(frozen=True, slots=True)
class SplitConfig:
    # A bib color must hold this long to count as a person. Shorter flips on a real match
    # were an undetected opponent crossing in front, lighting, or the box drifting onto
    # grass at a track's end; real switches kept the other bib for many seconds.
    min_run_votes: int = 15  # votes in a row (abstains skipped)
    min_run_s: float = 2.0


@dataclass(frozen=True, slots=True)
class Split:
    track_id: int  # original track
    new_track_id: int  # id of the part after the cut
    time_s: float
    team_before: int
    team_after: int


@dataclass(slots=True)
class _Run:
    label: int
    start: int  # index into the vote sequence (first vote)
    end: int  # last vote, inclusive


def row_teams(
    table: TrackTable, model: TeamModel, min_bib_saturation: float = MIN_TORSO_SATURATION
) -> IntArray:
    """Per row: team of the bib seen, or ABSTAIN.

    The nearest bib color wins with no distance limit: one frame's color drifts with the
    lighting, and a colored non-bib kit then votes for the same team on every frame.
    """
    sat = np.nan_to_num(table["torso_sat"], nan=0.0)
    ab = np.column_stack([table["torso_a"], table["torso_b"]])
    out = np.full(len(table), ABSTAIN, dtype=np.int64)
    for i in np.flatnonzero(sat >= min_bib_saturation):
        out[i] = model.nearest(ab[i])
    out[contact_rows(table)] = ABSTAIN
    return out


def label_runs(labels: IntArray, times: FloatArray, cfg: SplitConfig) -> list[_Run]:
    """Runs of one label in a vote sequence, after dropping runs too short to trust."""
    runs = _runs(labels)
    while True:
        weak = [i for i, r in enumerate(runs) if not _trusted(r, times, cfg)]
        if not weak:
            return runs
        # Drop the weakest run, then join neighbours that now agree.
        drop = min(weak, key=lambda i: runs[i].end - runs[i].start)
        del runs[drop]
        merged: list[_Run] = []
        for r in runs:
            if merged and merged[-1].label == r.label:
                merged[-1].end = r.end
            else:
                merged.append(r)
        runs = merged


def _runs(labels: IntArray) -> list[_Run]:
    runs: list[_Run] = []
    for i, label in enumerate(labels.tolist()):
        if runs and runs[-1].label == label:
            runs[-1].end = i
        else:
            runs.append(_Run(label, i, i))
    return runs


def _trusted(run: _Run, times: FloatArray, cfg: SplitConfig) -> bool:
    return (
        run.end - run.start + 1 >= cfg.min_run_votes
        and times[run.end] - times[run.start] >= cfg.min_run_s
    )


def split_tracks(
    table: TrackTable, model: TeamModel, cfg: SplitConfig | None = None
) -> tuple[TrackTable, list[Split]]:
    """Return the table with switched tracks cut into new track ids, and the cuts made."""
    cfg = cfg or SplitConfig()
    ids = table["track_id"].astype(np.int64)
    times = table["time_s"]
    votes = row_teams(table, model)
    new_ids = ids.copy()
    next_id = int(ids.max()) + 1 if len(ids) else 1
    splits: list[Split] = []

    for tid in np.unique(ids):
        rows: IntArray = np.flatnonzero(ids == tid)
        rows = rows[np.argsort(times[rows], kind="stable")]
        voting = rows[votes[rows] != ABSTAIN]
        runs = label_runs(votes[voting], times[voting], cfg)
        for prev, nxt in pairwise(runs):
            cut = (times[voting[prev.end]] + times[voting[nxt.start]]) / 2
            new_ids[rows[times[rows] > cut]] = next_id
            splits.append(Split(int(tid), next_id, float(cut), prev.label, nxt.label))
            next_id += 1
    return table.with_columns(track_id=new_ids.astype(np.float64)), splits


@dataclass(frozen=True, slots=True)
class VoteConfig:
    # Each frame where the player stands clear of everyone votes for a kit: one of the
    # two bibs, or no bib (a colored kit far from both bibs, or no color at all).
    # On the sample match every track >= 15s had >= 94% of its votes for one kit.
    # A few clear frames that agree are enough to keep a track out of the other team: a
    # red player with 6 clear red frames and 1 yellow was otherwise joined to a yellow
    # player as "unsure".
    # The median torso color used before put a red and a yellow player with white
    # inner shirts under bright light into "no bib" (white boxes).
    min_votes: int = 5
    min_share: float = 0.7
    # A bib reads as a bib in most clear frames (>= 87% for every player on both sample
    # matches). A white goalkeeper shirt under the floodlights is pale (saturation
    # ~0.15) and turns faintly yellow in a few frames only: counting just the frames
    # with a readable color made those few frames a "yellow" majority. When fewer than
    # this share of the clear frames read as the bib, the track stays unsure.
    min_bib_share_of_clear: float = 0.5


def vote_teams(
    table: TrackTable,
    model: TeamModel,
    tracks: Iterable[int],
    cfg: VoteConfig | None = None,
    kit_cfg: KitConfig | None = None,
) -> dict[int, int]:
    """Team per track from clear frames: 0/1, NO_TEAM, or UNSURE_TEAM.

    Nothing is decided on weak evidence. A red player pressed against a yellow one read
    yellow in 12 of 13 frames at 10s on the sample match; only 1 frame was clear. An
    unsure track waits for stitching, which joins it by position to the tracks before
    and after it, and then writes their team (and id) back to it.
    """
    cfg = cfg or VoteConfig()
    ids = table["track_id"].astype(np.int64)
    torso = np.column_stack([table["torso_sat"], table["torso_a"], table["torso_b"]])
    kits = detection_kits(torso, model, kit_cfg)
    contact = contact_rows(table)
    kits[contact] = UNKNOWN_KIT
    clear_rows = ~contact & ~np.isnan(torso).any(axis=1)
    out: dict[int, int] = {}
    for tid in tracks:
        rows = ids == tid
        v = kits[rows]
        counts = np.bincount(v[v != UNKNOWN_KIT], minlength=NO_BIB_KIT + 1)
        n = int(counts.sum())
        best = int(np.argmax(counts))
        clear = int((clear_rows & rows).sum())
        pale = best != NO_BIB_KIT and counts[best] < cfg.min_bib_share_of_clear * clear
        if n < cfg.min_votes or counts[best] < cfg.min_share * n or pale:
            out[tid] = UNSURE_TEAM
        else:
            out[tid] = NO_TEAM if best == NO_BIB_KIT else best
    return out


@dataclass(frozen=True, slots=True)
class StrayConfig:
    # ByteTrack sometimes revives a lost track on some box for a frame or two and loses it
    # again. On the sample match one such row at the end of a track made it overlap the
    # player's next track by 0.4s, so the two could not be joined (player 4 at 25s).
    max_rows: int = 3
    min_gap_s: float = 0.3


def trim_stray_ends(table: TrackTable, cfg: StrayConfig | None = None) -> tuple[TrackTable, int]:
    """Drop a track's first or last few rows when a gap separates them from the rest.

    Returns the table and the number of rows dropped.
    """
    cfg = cfg or StrayConfig()
    ids = table["track_id"].astype(np.int64)
    times = table["time_s"]
    drop = np.zeros(len(table), dtype=bool)
    for tid in np.unique(ids):
        rows = np.flatnonzero(ids == tid)
        rows = rows[np.argsort(times[rows], kind="stable")]
        if len(rows) <= 2 * cfg.max_rows:
            continue
        gaps = np.flatnonzero(np.diff(times[rows]) >= cfg.min_gap_s)
        if len(gaps) == 0:
            continue
        if gaps[0] + 1 <= cfg.max_rows:
            drop[rows[: gaps[0] + 1]] = True
        if len(rows) - 1 - gaps[-1] <= cfg.max_rows:
            drop[rows[gaps[-1] + 1 :]] = True
    return table.filter(~drop), int(drop.sum())


@dataclass(frozen=True, slots=True)
class GapConfig:
    # ByteTrack keeps a lost track for 2s and revives it on whichever box fits. On the
    # sample match, at 99.3s a yellow player's track was lost; 0.13s later a new track
    # started on him, 0.1m away; at 100.1s the old track was revived on another player
    # 1.8m off and kept his id. Cutting at every revival lets stitching, which sees both
    # candidates, decide which one continues the player.
    min_gap_s: float = 0.5


def split_at_gaps(table: TrackTable, cfg: GapConfig | None = None) -> tuple[TrackTable, int]:
    """Give every part of a track after a gap >= `min_gap_s` its own new track id.

    Returns the table and the number of cuts.
    """
    cfg = cfg or GapConfig()
    ids = table["track_id"].astype(np.int64)
    times = table["time_s"]
    new_ids = ids.copy()
    next_id = int(ids.max()) + 1 if len(ids) else 1
    cuts = 0
    for tid in np.unique(ids):
        rows = np.flatnonzero(ids == tid)
        rows = rows[np.argsort(times[rows], kind="stable")]
        for i in np.flatnonzero(np.diff(times[rows]) >= cfg.min_gap_s):
            new_ids[rows[i + 1 :]] = next_id
            next_id += 1
            cuts += 1
    return table.with_columns(track_id=new_ids.astype(np.float64)), cuts
