"""One table for every video of a day, so the day's totals run through `analyze` as one.

A day can hold several videos: chapters of one recording (GX01xxxx, GX02xxxx, ...) and
separate recordings. The cleaned tables are put one after another on a single clock (a
gap between them, so no movement or effort runs across the cut), with:

- players: one id per person. The same name in several videos is one person; without a
  name, ids carried over from the previous chapter (`clean`, `carried_from`) are one
  person, any other id stays separate (ids of unrelated videos mean nothing together);
- teams: numbered as in the day's first video, matched by bib colour (team numbers come
  from k-means and are not shared across videos).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pitch_eye.analytics.names import Names
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS

GAP_S = 1.0  # between two videos on the day's clock


@dataclass(frozen=True, slots=True)
class DayPart:
    """One cleaned video of the day, in playing order."""

    name: str  # session, e.g. 20261117/GX013494
    table: TrackTable
    names: Names
    team_colors: dict[int, str]  # team -> bib colour name (clean's meta)
    carried_from: str | None = None  # session whose players (and ids) this one continues


@dataclass(frozen=True, slots=True)
class Day:
    table: TrackTable
    names: Names
    team_of_part: list[dict[int, int]]  # per part: its team -> the day's team
    player_of_part: list[dict[int, int]]  # per part: its player -> the day's player
    seconds: list[float] = field(default_factory=list)  # length of each part
    # per part: add to its video's time to get the day's (its events go on this clock)
    offsets: list[float] = field(default_factory=list)


def combine_day(parts: list[DayPart]) -> Day:
    if not parts:
        raise ValueError("no cleaned video for this day")
    first_colors = {color: team for team, color in parts[0].team_colors.items()}
    player_key: dict[tuple[str, ...], int] = {}
    used: set[int] = set()
    chain_of: dict[str, int] = {}
    columns: dict[str, list[np.ndarray]] = {}
    names_out: dict[int, str] = {}
    teams_out: dict[int, str] = {}
    team_maps: list[dict[int, int]] = []
    player_maps: list[dict[int, int]] = []
    lengths: list[float] = []
    offsets: list[float] = []
    offset_s, offset_frame = 0.0, 0
    fresh = max((int(p.table["player_track"].max()) for p in parts if len(p.table)), default=0) + 1
    for i, part in enumerate(parts):
        # Chapters that carried players over share a chain: their ids are one person.
        chain = chain_of.get(part.carried_from or "", i)
        chain_of[part.name] = chain
        team_map = {team: first_colors.get(color, team) for team, color in part.team_colors.items()}
        table = part.table
        players = table["player_track"].astype(np.int64)
        player_map: dict[int, int] = {}
        for p in np.unique(players):
            name = part.names.players.get(int(p))
            keys: list[tuple[str, ...]] = [("id", str(chain), str(int(p)))]  # carried: same person
            if name:
                keys.append(("name", name.casefold()))  # named the same: the same person
            known = next((player_key[key] for key in keys if key in player_key), None)
            if known is None:
                known = int(p)
                if known in used:
                    known, fresh = fresh, fresh + 1
                used.add(known)
            for key in keys:
                player_key.setdefault(key, known)
            player_map[int(p)] = known
            if name:
                names_out[known] = name
        for team_id, label in part.names.teams.items():
            teams_out.setdefault(team_map.get(team_id, team_id), label)
        t = table["time_s"]
        start = float(t.min())
        length = float(t.max()) - start
        frame = table["frame"].astype(np.int64)
        step = float(np.median(np.diff(np.unique(t)))) if len(np.unique(t)) > 1 else 0.0
        frames_per_s = 1.0 / step if step > 0 else 0.0
        team_col = table["team"].astype(np.int64)
        new_cols = dict(table.columns)
        new_cols["time_s"] = t - start + offset_s
        offsets.append(offset_s - start)
        new_cols["frame"] = (frame - frame.min() + offset_frame).astype(np.float64)
        new_cols["player_track"] = np.array([player_map[int(p)] for p in players], dtype=np.float64)
        new_cols["team"] = np.array(
            [team_map.get(int(x), int(x)) if x in BIB_TEAMS else int(x) for x in team_col],
            dtype=np.float64,
        )
        for col, v in new_cols.items():
            columns.setdefault(col, []).append(v)
        offset_s += length + GAP_S
        offset_frame += int(frame.max() - frame.min()) + 1 + round(GAP_S * frames_per_s)
        team_maps.append(team_map)
        player_maps.append(player_map)
        lengths.append(length)
    shared = set.intersection(*(set(c) for c in (p.table.columns for p in parts)))
    table = TrackTable({k: np.concatenate(v) for k, v in columns.items() if k in shared})
    return Day(table, Names(names_out, teams_out), team_maps, player_maps, lengths, offsets)
