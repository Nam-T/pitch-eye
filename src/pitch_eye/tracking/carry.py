"""Carry players over from the previous video of the same match.

A GoPro splits a long recording into chapters (GX01xxxx, GX02xxxx, ...): the second
starts the moment the first ends, with the same people on the pitch. Without this, each
video gives its players new ids, and a few short pieces at the start of the second can
be joined to the wrong teammate (sample 20261117: the first 6s of two players crossed).

The players on the pitch in the last frame of the previous video are carried over: their
id, team colour, last measured position and the appearance of their clear crops. The
closed roster (`roster.Carried`) starts their paths from there. Every player of that
video (those who went off too) is also in the gallery of known people the roster labels
pieces with.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.appearance import sample_rows
from pitch_eye.tracking.fill import MEASURED
from pitch_eye.tracking.roster import Carried
from pitch_eye.tracking.table import MIN_TORSO_SATURATION, TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS, NO_TEAM, TeamModel


@dataclass(frozen=True, slots=True)
class PreviousPlayer:
    player: int
    team: int  # in the previous video (team numbers are not shared across videos)
    kit_ab: FloatArray  # median bib colour, Lab (a, b); NaN without a bib
    last_xy: FloatArray
    seen_before_end_s: float  # last measured this long before that video ended
    descriptors: FloatArray
    on_pitch: bool  # in its last frame


def previous_players(
    table: TrackTable, video: Path | None, window_s: float = np.inf
) -> list[PreviousPlayer]:
    """Every player of a cleaned video (`tracks_clean.csv`), with their crops in its last
    `window_s`, and whether they were on the pitch in its last frame."""
    end_frame = table["frame"].max()
    end_s = float(table["time_s"].max())
    player = table["player_track"].astype(np.int64)
    team = table["team"].astype(np.int64)
    on_at_end = set(np.unique(player[table["frame"] == end_frame]).tolist())
    measured = table["filled"] == MEASURED
    recent = table.filter(measured & (table["time_s"] >= end_s - window_s))
    samples = sample_rows(video, recent) if video is not None and len(recent) else None
    recent_player = recent["player_track"].astype(np.int64)
    out: list[PreviousPlayer] = []
    for p in np.unique(player):
        rows = np.flatnonzero(measured & (player == p))
        if len(rows) == 0:
            continue
        g = int(team[rows[0]])
        if g not in BIB_TEAMS and g != NO_TEAM:
            continue
        last = rows[np.argmax(table["time_s"][rows])]
        colored = rows[table["torso_sat"][rows] >= MIN_TORSO_SATURATION]
        ab = np.column_stack([table["torso_a"][colored], table["torso_b"][colored]])
        if samples is not None:
            descriptors = samples.descriptors[recent_player[samples.rows] == p]
        else:
            descriptors = np.empty((0, 0))
        out.append(
            PreviousPlayer(
                player=int(p),
                team=g,
                kit_ab=np.nanmedian(ab, axis=0) if len(ab) else np.full(2, np.nan),
                last_xy=np.array([table["x_m"][last], table["y_m"][last]]),
                seen_before_end_s=end_s - float(table["time_s"][last]),
                descriptors=descriptors,
                on_pitch=int(p) in on_at_end,
            )
        )
    return out


def carry_over(players: list[PreviousPlayer], team_model: TeamModel) -> tuple[Carried, ...]:
    """The previous players in this video's teams: bibs by nearest colour."""
    out: list[Carried] = []
    for p in players:
        if p.team == NO_TEAM:
            group = NO_TEAM
        elif np.isfinite(p.kit_ab).all():
            group = team_model.nearest(p.kit_ab)
        else:
            continue
        out.append(
            Carried(p.player, group, p.last_xy, -p.seen_before_end_s, p.descriptors, p.on_pitch)
        )
    return tuple(out)
