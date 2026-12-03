"""Raw tracks -> one id per player: the steps of `pitch-eye clean`, in order.

See docs/en/stitching.md for every rule and the measurements behind it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.appearance import RowSamples, sample_rows, track_appearance
from pitch_eye.tracking.carry import PreviousPlayer, carry_over
from pitch_eye.tracking.duplicates import (
    Duplicate,
    Handover,
    find_duplicates,
    find_handovers,
    fold_duplicates,
    merge_handovers,
)
from pitch_eye.tracking.fill import FillConfig, fill_gaps
from pitch_eye.tracking.identity import (
    Identification,
    IdentityConfig,
    refine_with_gallery,
)
from pitch_eye.tracking.roster import (
    SUB_WINDOW_S,
    RosterConfig,
    RosterResult,
    Substitution,
    assign_roster,
    identity_space,
    one_box_per_player,
)
from pitch_eye.tracking.smooth import smooth_tracks
from pitch_eye.tracking.split import (
    Split,
    split_at_gaps,
    split_tracks,
    trim_stray_ends,
    vote_teams,
)
from pitch_eye.tracking.stitch import StitchConfig, StitchResult, stitch_tracks
from pitch_eye.tracking.swaps import KIT_CHANGE, Swap, cut_swaps, find_kit_jumps, find_swaps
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
    identifications: list[Identification] = field(default_factory=list)
    filled_rows: int = 0  # rows added for players on the pitch but not detected
    roster: RosterResult | None = None  # closed roster (no substitute before a time)
    samples: RowSamples | None = None  # sampled crops of `prepared` (reusable)
    swaps: list[Swap] = field(default_factory=list)  # tracks that jumped onto a teammate


def clean_tracks(
    raw: TrackTable,
    pitch: PitchTemplate,
    video: Path | None,
    *,
    log: Log = print,
    appearance: dict[int, FloatArray] | None = None,
    samples: RowSamples | None = None,
    identity: IdentityConfig | None = None,
    subs: tuple[Substitution, ...] = (),
    previous: list[PreviousPlayer] | None = None,
    fill: bool = True,
    smooth: bool = True,
) -> CleanResult:
    """Run every cleaning step. `appearance` skips reading the video (cached from a run on
    the same raw tracks); so does `samples`, the clear crops behind it. `subs`: the only
    changes to the roster after `identity.no_new_players_before_s` (closed roster);
    `previous`: players on the pitch at the end of the previous video of the match, who
    start this one and keep their ids (closed roster only)."""
    grid_frames, first_row = np.unique(raw["frame"].astype(np.int64), return_index=True)
    grid_times = raw["time_s"][first_row]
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
    if handovers:
        # An unsure id that got its player back now holds that player's clear frames:
        # vote again. (Sample 20261117: 26 crowded frames reading the wrong bib took a
        # red player's 54s back, stayed "unsure" and were stitched into a yellow player.)
        unsure_now = [tid for tid, team in teams.items() if team == UNSURE_TEAM]
        teams.update(vote_teams(table, team_model, unsure_now))

    if appearance is None:
        appearance = {}
        if video is None:
            log("No --video: appearance is unknown, only short gaps (<= 3s) are joined")
        else:
            log(f"Reading player appearance from {video} ...")
            samples = sample_rows(video, table)
            appearance = track_appearance(table, samples)
            log(f"  appearance for {len(appearance)}/{len(summaries)} tracks")
    cfg = StitchConfig(pitch=pitch)
    result = stitch_tracks(summaries, teams, cfg, appearance)
    identifications: list[Identification] = []
    if samples is not None:
        gallery_cfg = identity
        if identity is not None and subs and identity.no_new_players_before_s is not None:
            # Fragments are forced onto players already on the pitch only before the
            # first substitute could have come on.
            first_sub = min(s.time_s for s in subs) - SUB_WINDOW_S
            gallery_cfg = dataclasses.replace(
                identity,
                no_new_players_before_s=min(identity.no_new_players_before_s, first_sub),
            )
        result, identifications = refine_with_gallery(
            result, summaries, table, samples, gallery_cfg
        )
        for ident in identifications:
            verb = {"detached": "looks like", "rejoined": "is", "roster": "can only be"}[ident.kind]
            log(
                f"  {ident.kind}: tracks {ident.track_ids} of {ident.from_player} {verb} "
                f"player {ident.to_player} (distance {ident.distance:.2f}, "
                f"{ident.ratio:.1f}x nearer than the next)"
            )

    roster: RosterResult | None = None
    swaps: list[Swap] = []
    if identity is not None and identity.no_new_players_before_s is not None:
        carried = carry_over(previous or [], team_model)
        if carried:
            log(f"  gallery of {len(carried)} players from the previous video")
        for c in (c for c in carried if c.on_pitch):
            log(
                f"  carried over: player {c.player} (team {c.group}) last seen at "
                f"{c.last_xy.round(1).tolist()} {-c.last_seen_s:.1f}s before this video"
            )
        roster_cfg = RosterConfig(
            until_s=identity.no_new_players_before_s, subs=subs, carried=carried
        )
        model, _, _ = identity_space(result, summaries, table, samples, roster_cfg)
        if model is not None and samples is not None:
            team_of = {t: result.team[p] for t, p in result.player_track.items()}
            swaps = find_swaps(table, samples, model, team_of)
        swapped = {sw.track_id for sw in swaps}
        first_id = 1 + max([int(np.nanmax(table["track_id"])), *(sw.new_track_id for sw in swaps)])
        swaps += [
            sw
            for sw in find_kit_jumps(table, first_id)
            if sw.track_id in result.player_track and sw.track_id not in swapped
        ]
        if swaps:
            table = cut_swaps(table, swaps)
            summaries = summarize_tracks(table, pitch)
            player_track = dict(result.player_track)
            team = dict(result.team)
            for sw in swaps:
                player_track[sw.new_track_id] = sw.new_track_id
                team[sw.new_track_id] = team[player_track[sw.track_id]]
                if sw.other_track == KIT_CHANGE:
                    log(
                        f"  track {sw.track_id} jumped between a no-bib kit and a bib at "
                        f"{sw.time_s:.1f}s: rest is track {sw.new_track_id}"
                    )
                    continue
                why = (
                    "no clear crops; teammate lost there, a new track took the spot it left"
                    if np.isnan(sw.change)
                    else f"looks {sw.change:.2f} different after, {sw.to_other:.2f} from "
                    "the teammate"
                )
                log(
                    f"  track {sw.track_id} jumped onto teammate {sw.other_track} at "
                    f"{sw.time_s:.1f}s ({why}): rest is track {sw.new_track_id}"
                )
            result = dataclasses.replace(result, player_track=player_track, team=team)
        roster = assign_roster(
            result,
            summaries,
            table,
            samples,
            roster_cfg,
        )
        result = roster.result
        for track, (old, new) in sorted(roster.moved.items()):
            log(f"  roster: track {track} moved from player {old} to player {new}")
        if roster.dropped:
            lost = sum(summaries[t].duration_s for t in roster.dropped)
            log(
                f"  roster: {len(roster.dropped)} pieces ({lost:.0f}s) fit no player on the "
                f"pitch, dropped: {roster.dropped}"
            )

    ids = table["track_id"].astype(np.int64)
    kept = table.filter(np.isin(ids, list(result.player_track)))
    kept_ids = kept["track_id"].astype(np.int64)
    player = np.array([result.player_track[int(t)] for t in kept_ids], dtype=np.int64)
    kept = kept.with_columns(
        team=np.array([result.team[int(p)] for p in player], dtype=np.float64),
        player_track=player.astype(np.float64),
    )
    if roster is not None:
        kept, doubled = one_box_per_player(kept)
        if doubled:
            log(f"  roster: {doubled} rows where two pieces of one player overlapped, kept one")
    filled_rows = 0
    if fill:
        on_pitch_until = identity.no_new_players_before_s if identity is not None else None
        fill_cfg = FillConfig(
            on_pitch_until_s=on_pitch_until,
            on_pitch=roster.on_pitch if roster is not None else None,
        )
        kept, filled_rows = fill_gaps(kept, grid_frames, grid_times, pitch, fill_cfg)
        if filled_rows:
            log(f"  {filled_rows} rows filled where a player on the pitch was not detected")
    if smooth:
        kept = smooth_tracks(kept)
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
        identifications=identifications,
        filled_rows=filled_rows,
        roster=roster,
        samples=samples,
        swaps=swaps,
    )
