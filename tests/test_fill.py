import numpy as np
import pytest

from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.tracking.fill import BETWEEN, HELD, MEASURED, FillConfig, fill_gaps
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import UNSURE_TEAM

FPS = 10.0
PITCH = PitchTemplate(50.0, 30.0)
GRID = np.arange(0, 301)  # 30s of frames
TIMES = GRID / FPS


Rows = dict[str, np.ndarray]


def _rows(
    player: int,
    team: int,
    t0: float,
    t1: float,
    start: tuple[float, float],
    end: tuple[float, float],
) -> Rows:
    t = np.arange(t0, t1 + 1e-9, 1 / FPS)
    frac = np.linspace(0, 1, len(t))
    n = len(t)
    box = np.full(n, 100.0)
    return {
        "frame": np.round(t * FPS),
        "time_s": t,
        "track_id": np.full(n, float(player)),
        "confidence": np.full(n, 0.9),
        "x1": box,
        "y1": box,
        "x2": box + 20,
        "y2": box + 60,
        "x_m": start[0] + frac * (end[0] - start[0]),
        "y_m": start[1] + frac * (end[1] - start[1]),
        "team": np.full(n, float(team)),
        "player_track": np.full(n, float(player)),
    }


def _table(*parts: Rows) -> TrackTable:
    return TrackTable({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def _player(table: TrackTable, player: int) -> TrackTable:
    return table.filter(table["player_track"] == player)


def test_player_hidden_mid_pitch_stays_on_the_map() -> None:
    table = _table(
        _rows(1, 0, 0, 10, (10, 10), (20, 10)),  # lost at 10s mid-pitch ...
        _rows(1, 0, 14, 30, (24, 10), (30, 10)),  # ... found 4s later, 4m on
    )
    out, added = fill_gaps(table, GRID, TIMES, PITCH)
    me = _player(out, 1)
    assert added == 39 and len(me) == len(GRID)  # every frame of the match
    gap = me.filter(me["filled"] == BETWEEN)
    assert gap["time_s"].min() == pytest.approx(10.1) and gap["time_s"].max() == pytest.approx(13.9)
    assert np.all(np.diff(gap["x_m"]) > 0) and np.all((gap["x_m"] > 20) & (gap["x_m"] < 24))
    assert np.isnan(gap["x1"]).all()  # a position, not a detection: no box
    assert (me["filled"][me["track_id"] >= 0] == MEASURED).all()


def test_player_who_went_off_for_water_is_not_drawn_on_the_pitch() -> None:
    table = _table(
        _rows(1, 0, 0, 5, (20, 10), (25, 0.5)),  # walks off at the near sideline
        _rows(1, 0, 28, 30, (26, 0.5), (26, 3)),  # back 23s later at the same line
    )
    _, added = fill_gaps(table, GRID, TIMES, PITCH)
    assert added == 0


def test_before_the_first_substitution_starters_are_held_where_first_seen() -> None:
    starters = [_rows(p, 0, 0, 30, (5 + 5 * p, 10), (5 + 5 * p, 12)) for p in range(1, 6)]
    late = _rows(6, 0, 6, 30, (40, 5), (42, 5))  # in the camera's blind spot until 6s
    sub = _rows(7, 0, 19.5, 30, (25, 0.5), (25, 5))  # comes on just before the 20s mark
    table = _table(*starters, late, sub)
    out, _ = fill_gaps(table, GRID, TIMES, PITCH, FillConfig(on_pitch_until_s=20.0))
    held = _player(out, 6).filter(_player(out, 6)["filled"] == HELD)
    assert held["time_s"].min() == 0 and held["time_s"].max() == pytest.approx(5.9)
    assert np.allclose(held["x_m"], 40)
    assert (_player(out, 7)["filled"] == MEASURED).all()  # six on already: not held back
    plain, _ = fill_gaps(table, GRID, TIMES, PITCH)
    assert (_player(plain, 6)["filled"] != HELD).all()  # without the match fact, no guess


def test_box_of_unsure_team_is_not_filled() -> None:
    table = _table(
        _rows(1, UNSURE_TEAM, 0, 2, (10, 10), (11, 10)),
        _rows(1, UNSURE_TEAM, 3, 4, (12, 10), (13, 10)),
    )
    _, added = fill_gaps(table, GRID, TIMES, PITCH, FillConfig(on_pitch_until_s=30.0))
    assert added == 0


def test_substitutes_are_held_only_while_the_roster_puts_them_on() -> None:
    leaver = _rows(1, 0, 2, 12, (20, 10), (25, 1))  # missed at kick-off, off at 15s
    joiner = _rows(2, 0, 18, 26, (25, 1), (30, 10))  # on at 15s, lost before the end
    table = _table(leaver, joiner)
    on_pitch = {1: [(-np.inf, 12.0)], 2: [(18.0, np.inf)]}
    cfg = FillConfig(on_pitch_until_s=np.inf, on_pitch=on_pitch)
    out, _ = fill_gaps(table, GRID, TIMES, PITCH, cfg)
    one, two = _player(out, 1), _player(out, 2)
    assert one["time_s"].min() == 0 and one["time_s"].max() == pytest.approx(12.0)
    assert two["time_s"].min() == pytest.approx(18.0) and two["time_s"].max() == 30.0


def test_nothing_is_filled_between_two_stints_of_one_player() -> None:
    # Off at 8s, back on at 22s (same id): mid-pitch both times, so the "went off at a
    # line" rule would not see it; only the stints can.
    first = _rows(1, 0, 0, 8, (20, 15), (22, 15))
    second = _rows(1, 0, 22, 30, (30, 15), (32, 15))
    table = _table(first, second)
    on_pitch = {1: [(-np.inf, 8.0), (22.0, np.inf)]}
    out, _ = fill_gaps(table, GRID, TIMES, PITCH, FillConfig(np.inf, on_pitch=on_pitch))
    t = _player(out, 1)["time_s"]
    assert not ((t > 8.05) & (t < 21.95)).any()
    assert t.min() == 0 and t.max() == pytest.approx(30.0)
