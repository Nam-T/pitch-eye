"""Keep every player on the map while the detector misses them.

A player on the pitch cannot vanish, but the detector flickers: hidden behind a teammate,
in the camera's blind spot under the near sideline, blurred in a sprint. Gaps in a
player's rows would read as "not playing" in every statistic (time on the pitch,
distance, heatmap, team shape), so `fill_gaps` adds a row on every missing frame:

- between two sightings of the same player: position interpolated in a straight line
  (`filled = 1`). Distance run is underestimated there (a straight line is the shortest
  way), never invented.
- before the first / after the last sighting, only when the match says the player was on
  the pitch (no substitute had come on yet, `on_pitch_until_s`): the nearest known
  position is held (`filled = 2`). Where they really were is unknown.

With a closed roster the stints of each player are known (`on_pitch`): each stint is
filled on its own, from its own sightings, and nothing is filled between two stints (a
player off the pitch for three minutes was not running in a straight line meanwhile;
sample 20261117, fifth chapter).

Not filled: a long gap that starts and ends at a line (the player went off, for water),
and tracks whose team is still unsure (boxes around two players). Image boxes are left
empty on filled rows: they are positions on the pitch, not detections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.detection.detections import FloatArray, IntArray
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import NO_TEAM, UNSURE_TEAM

MEASURED, BETWEEN, HELD = 0, 1, 2  # values of the `filled` column


@dataclass(frozen=True, slots=True)
class FillConfig:
    max_gap_on_pitch_s: float = 20.0  # longer, from a line back to a line: went off
    line_margin_m: float = 2.0  # this close to a line counts as "at a line"
    on_pitch_until_s: float | None = None  # no one left or came on before this time
    # 7-a-side: six bibs per team, the two keepers without a bib. Held rows never put more
    # players of a team on the pitch than this (a substitute first seen just before
    # `on_pitch_until_s` is not held back to kick-off).
    team_size: int = 6
    no_bib_size: int = 2
    # Per player, the stints they are known to be on the pitch (closed roster with
    # substitutions, `roster.RosterResult.on_pitch`); overrides `on_pitch_until_s` for them.
    on_pitch: dict[int, list[tuple[float, float]]] | None = None


def fill_gaps(
    table: TrackTable,
    frames: IntArray,
    times: FloatArray,
    pitch: PitchTemplate,
    cfg: FillConfig | None = None,
) -> tuple[TrackTable, int]:
    """Add rows for the frames each player is missing; returns the table and rows added.

    `frames` / `times`: every processed frame of the video (frame index, seconds).
    """
    cfg = cfg or FillConfig()
    order = np.argsort(frames)
    frames, times = np.asarray(frames, dtype=np.int64)[order], np.asarray(times)[order]
    players = table["player_track"].astype(np.int64)
    teams = table["team"].astype(np.int64)
    new: list[dict[str, FloatArray]] = []
    held: list[tuple[float, int, int, dict[str, FloatArray]]] = []
    for player in np.unique(players):
        rows = np.flatnonzero(players == player)
        team = int(teams[rows[0]])
        if team == UNSURE_TEAM:
            continue
        rows = rows[np.argsort(table["frame"][rows], kind="stable")]
        known = (cfg.on_pitch or {}).get(int(player))
        part = (
            _fill_stints(table, rows, frames, times, pitch, cfg, known)
            if known
            else _fill_player(table, rows, frames, times, pitch, cfg, None)
        )
        if part is None:
            continue
        part["player_track"] = np.full(len(part["frame"]), float(player))
        part["team"] = np.full(len(part["frame"]), float(team))
        is_held = part["filled"] == HELD
        new.append({k: v[~is_held] for k, v in part.items()})
        if is_held.any():
            first_seen = float(table["time_s"][rows].min())
            held.append((first_seen, int(player), team, {k: v[is_held] for k, v in part.items()}))
    # Held rows only where the team is not full, players seen earliest first.
    count = _on_pitch(
        np.concatenate([table["frame"], *(p["frame"] for p in new)]).astype(np.int64),
        np.concatenate([teams, *(p["team"] for p in new)]).astype(np.int64),
        np.concatenate([players, *(p["player_track"] for p in new)]).astype(np.int64),
    )
    for _, _, team, part in sorted(held, key=lambda h: (h[0], h[1])):
        size = cfg.no_bib_size if team == NO_TEAM else cfg.team_size
        f = part["frame"].astype(np.int64)
        room = np.array([count.get((int(x), team), 0) < size for x in f], dtype=bool)
        if room.any():
            new.append({k: v[room] for k, v in part.items()})
            for x in f[room]:
                count[(int(x), team)] = count.get((int(x), team), 0) + 1
    filled = table.with_columns(filled=np.full(len(table), float(MEASURED)))
    if not new:
        return filled, 0
    new = [p for p in new if len(p["frame"])]
    if not new:
        return filled, 0
    added = sum(len(p["frame"]) for p in new)
    columns = {}
    for name, values in filled.columns.items():
        extra = [p.get(name, np.full(len(p["frame"]), np.nan)) for p in new]
        columns[name] = np.concatenate([values, *extra])
    out = TrackTable(columns)
    sort = np.lexsort((out["player_track"], out["frame"]))
    return TrackTable({k: v[sort] for k, v in out.columns.items()}), added


def _fill_stints(
    table: TrackTable,
    rows: IntArray,
    frames: IntArray,
    times: FloatArray,
    pitch: PitchTemplate,
    cfg: FillConfig,
    stints: list[tuple[float, float]],
) -> dict[str, FloatArray] | None:
    """`_fill_player` on each stint alone: its own sightings, frames inside it only."""
    t = table["time_s"][rows]
    parts = []
    for start, end in stints:
        inside = (times >= start) & (times <= end)
        own = (t >= start) & (t <= end)
        if not inside.any() or not own.any():
            continue
        part = _fill_player(
            table, rows[own], frames[inside], times[inside], pitch, cfg, (start, end)
        )
        if part is not None:
            parts.append(part)
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _fill_player(
    table: TrackTable,
    rows: IntArray,
    frames: IntArray,
    times: FloatArray,
    pitch: PitchTemplate,
    cfg: FillConfig,
    on_pitch: tuple[float, float] | None,
) -> dict[str, FloatArray] | None:
    seen = table["frame"][rows].astype(np.int64)
    xy = np.column_stack([table["x_m"][rows], table["y_m"][rows]])
    valid = ~np.isnan(xy).any(axis=1)
    if not valid.any():
        return None
    seen_valid, xy_valid = seen[valid], xy[valid]
    t_seen = table["time_s"][rows][valid]

    missing = ~np.isin(frames, seen)
    first, last = seen.min(), seen.max()
    between = missing & (frames > first) & (frames < last)
    # Gaps where the player most likely went off: long, leaving and coming back at a line.
    for a, b in _runs(np.flatnonzero(between)):
        before = np.searchsorted(seen_valid, frames[a]) - 1
        after = np.searchsorted(seen_valid, frames[b])
        if before < 0 or after >= len(seen_valid):
            continue
        long_gap = t_seen[after] - t_seen[before] > cfg.max_gap_on_pitch_s
        if (
            long_gap
            and _at_line(xy_valid[before], pitch, cfg)
            and _at_line(xy_valid[after], pitch, cfg)
        ):
            between[a : b + 1] = False
    held = np.zeros_like(missing)
    if on_pitch is not None:
        on = (times >= on_pitch[0]) & (times <= on_pitch[1])
        if cfg.on_pitch_until_s is not None:
            on &= times < cfg.on_pitch_until_s
        held |= missing & on & ((frames < first) | (frames > last))
    elif cfg.on_pitch_until_s is not None:
        on = times < cfg.on_pitch_until_s
        if times[frames == first].min(initial=np.inf) < cfg.on_pitch_until_s:
            held |= missing & on & (frames < first)
        if times[frames == last].max(initial=-np.inf) < cfg.on_pitch_until_s:
            held |= missing & on & (frames > last)
    take = between | held
    if not take.any():
        return None
    f = frames[take]
    x = np.interp(f, seen_valid, xy_valid[:, 0])  # holds the end values outside the range
    y = np.interp(f, seen_valid, xy_valid[:, 1])
    return {
        "frame": f.astype(np.float64),
        "time_s": times[take],
        "track_id": np.full(len(f), -1.0),
        "confidence": np.zeros(len(f)),
        "x_m": x,
        "y_m": y,
        "filled": np.where(held[take], float(HELD), float(BETWEEN)),
    }


def _on_pitch(frames: IntArray, teams: IntArray, players: IntArray) -> dict[tuple[int, int], int]:
    """Distinct players per (frame, team)."""
    unique = {(int(f), int(t), int(p)) for f, t, p in zip(frames, teams, players, strict=True)}
    count: dict[tuple[int, int], int] = {}
    for f, t, _ in unique:
        count[(f, t)] = count.get((f, t), 0) + 1
    return count


def _runs(idx: IntArray) -> list[tuple[int, int]]:
    """Consecutive index runs as (first, last)."""
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _at_line(xy: FloatArray, pitch: PitchTemplate, cfg: FillConfig) -> bool:
    x, y = float(xy[0]), float(xy[1])
    to_line = min(x, pitch.length_m - x, y, pitch.width_m - y)
    return to_line <= cfg.line_margin_m
