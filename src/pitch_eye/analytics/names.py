"""Names for the stitched ids, given by a person who watched the match.

A JSON file kept next to the outputs (never committed: names of real people):

    {"teams": {"0": "Đỏ", "1": "Vàng"}, "players": {"1": "mymy", "3": "đại"}}

Ids without a name keep their number; keepers without a name are shown as keepers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pitch_eye.tracking.teams import NO_TEAM


@dataclass(frozen=True, slots=True)
class Names:
    players: dict[int, str] = field(default_factory=dict)
    teams: dict[int, str] = field(default_factory=dict)

    def player(self, player: int, team: int) -> str:
        if player in self.players:
            return self.players[player]
        return f"#{player} (thủ môn)" if team == NO_TEAM else f"#{player}"

    def team(self, team: int, default: str) -> str:
        if team == NO_TEAM:
            return "Thủ môn"
        return self.teams.get(team, default)


def load_names(path: Path) -> Names:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read names file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object with 'players' and 'teams'")
    return Names(
        players=_id_map(data.get("players", {}), path, "players"),
        teams=_id_map(data.get("teams", {}), path, "teams"),
    )


def _id_map(raw: object, path: Path, key: str) -> dict[int, str]:
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: '{key}' must map ids to names")
    out: dict[int, str] = {}
    for k, v in raw.items():
        try:
            ident = int(k)
        except ValueError:
            raise ValueError(f"{path}: '{key}' key {k!r} is not an id") from None
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{path}: '{key}' name for {k} must be a non-empty string")
        out[ident] = v.strip()
    return out
