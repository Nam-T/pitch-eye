"""Raw tracks -> one id per player: the steps of `pitch-eye clean`, in order.

See docs/stitching.md for every rule and the measurements behind it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.appearance import sample_rows, track_appearance
from pitch_eye.tracking.duplicates import (
    Duplicate,
    Handover,
    find_duplicates,
    find_handovers,
    fold_duplicates,
    merge_handovers,
)
from pitch_eye.tracking.split import (
    Split,
    split_at_gaps,
    split_tracks,
    trim_stray_ends,
    vote_teams,
)
from pitch_eye.tracking.stitch import StitchConfig, StitchResult, stitch_tracks
from pitch_eye.tracking.table import TrackSummary, TrackTable, summarize_tracks
from pitch_eye.tracking.teams import UNSURE_TEAM, TeamModel, classify_teams

Log = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class CleanResult:
    table: TrackTable  # kept rows, with `team` and `player_track` columns
    prepared: TrackTable  # every row before stitching dropped junk / sideline tracks
    summaries: dict[int, TrackSummary]
    teams: dict[int, int]  # per track, before stitching decided the unsure ones
    team_model: TeamModel
    appearance: dict[int, FloatArray]
    stitch: StitchResult
    stitch_config: StitchConfig
    splits: list[Split] = field(default_factory=list)
    duplicates: list[Duplicate] = field(default_factory=list)
    handovers: list[Handover] = field(default_factory=list)
    stray_rows: int = 0
    revivals: int = 0  # tracks cut where they were lost and revived


def clean_tracks(
    raw: TrackTable,
    pitch: PitchTemplate,
    video: Path | None,
    *,
    log: Log = print,
    appearance: dict[int, FloatArray] | None = None,
) -> CleanResult:
    """Run every cleaning step. `appearance` skips reading the video (cached from a run on
    the same raw tracks)."""
    raw, stray = trim_stray_ends(raw)
    if stray:
        log(f"  dropped {stray} stray rows (a lost track revived for a frame or two)")
    raw = raw.with_columns(source_track=raw["track_id"])
    raw, revivals = split_at_gaps(raw)
    if revivals:
        log(f"  cut {revivals} tracks where they were lost and revived: stitching decides")
    _, first_model = classify_teams(summarize_tracks(raw, pitch))
    table, splits = split_tracks(raw, first_model)
    for cut in splits:
        log(
            f"  cut track {cut.track_id} at {cut.time_s:.1f}s (bib changed "
            f"{cut.team_before} -> {cut.team_after}): rest is track {cut.new_track_id}"
        )
    summaries = summarize_tracks(table, pitch)
    _, team_model = classify_teams(summaries)  # bib colors, again on tracks now pure
    teams = vote_teams(table, team_model, summaries)  # weak evidence: decided by the chain
    unsure = sorted(t for t, team in teams.items() if team == UNSURE_TEAM)
    if unsure:
        log(f"  team unsure (too few clear frames), decided by stitching: {unsure}")

    duplicates = find_duplicates(table, summaries, teams)
    for dup in duplicates:
        log(
            f"  track {dup.track_id} is a second box on track {dup.host_track}'s player "
            f"({dup.distance_m:.1f}m apart, together in {dup.shared_frames:.0%} of frames)"
        )
    if duplicates:
        table = fold_duplicates(table, duplicates)
        summaries = summarize_tracks(table, pitch)
        teams = {tid: teams[tid] for tid in summaries}  # hosts keep their team
    # Merging one handover can make another appear (the merged id now overlaps the next
    # one): repeat until none is left.
    handovers: list[Handover] = []
    for _ in range(5):
        found = find_handovers(table, summaries, teams)
        if not found:
            break
        for h in found:
            log(
                f"  track {h.track_id} took over track {h.original_track}'s player "
                f"({h.overlap_s:.1f}s together, {h.distance_m:.2f}m apart, "
                f"box overlap {h.iou:.2f}, heads {h.head_offset:.2f} box widths apart): "
                f"back to {h.original_track}"
            )
        handovers.extend(found)
        table = merge_handovers(table, found)
        summaries = summarize_tracks(table, pitch)
        teams = {tid: teams[tid] for tid in summaries}

    if appearance is None:
        appearance = {}
        if video is None:
            log("No --video: appearance is unknown, only short gaps (<= 3s) are joined")
        else:
            log(f"Reading player appearance from {video} ...")
            appearance = track_appearance(table, sample_rows(video, table))
            log(f"  appearance for {len(appearance)}/{len(summaries)} tracks")
    cfg = StitchConfig(pitch=pitch)
    result = stitch_tracks(summaries, teams, cfg, appearance)

    ids = table["track_id"].astype(np.int64)
    kept = table.filter(np.isin(ids, list(result.player_track)))
    kept_ids = kept["track_id"].astype(np.int64)
    player = np.array([result.player_track[int(t)] for t in kept_ids], dtype=np.int64)
    kept = kept.with_columns(
        team=np.array([result.team[int(p)] for p in player], dtype=np.float64),
        player_track=player.astype(np.float64),
    )
    return CleanResult(
        table=kept,
        prepared=table,
        summaries=summaries,
        teams=teams,
        team_model=team_model,
        appearance=appearance,
        stitch=result,
        stitch_config=cfg,
        splits=splits,
        duplicates=duplicates,
        handovers=handovers,
        stray_rows=stray,
        revivals=revivals,
    )
