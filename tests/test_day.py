import numpy as np

from pitch_eye.analytics.day import GAP_S, DayPart, combine_day
from pitch_eye.analytics.names import Names
from pitch_eye.tracking.table import TrackTable

FPS = 10.0


def _part(players: dict[int, int], seconds: float) -> TrackTable:
    """Every player (id -> team) standing still for `seconds`."""
    t = np.arange(0, seconds + 1e-9, 1 / FPS)
    cols: dict[str, list[np.ndarray]] = {}
    for p, team in players.items():
        for k, v in {
            "frame": np.round(t * FPS),
            "time_s": t,
            "player_track": np.full(len(t), float(p)),
            "team": np.full(len(t), float(team)),
            "x_m": np.full(len(t), 10.0),
            "y_m": np.full(len(t), 10.0),
        }.items():
            cols.setdefault(k, []).append(v)
    return TrackTable({k: np.concatenate(v) for k, v in cols.items()})


def test_chapters_and_names_make_one_player_per_person() -> None:
    first = DayPart(
        "d/GX013494",
        _part({803: 0, 13: 1, 5: 1}, 10),
        Names({803: "A", 13: "B"}, {0: "Đỏ"}),
        {0: "orange", 1: "yellow"},
    )
    # Next chapter: ids carried over; k-means numbered the teams the other way round.
    second = DayPart(
        "d/GX023494",
        _part({803: 1, 13: 0, 5: 0}, 5),
        Names({803: "A"}),
        {0: "yellow", 1: "orange"},
        carried_from="d/GX013494",
    )
    # Another recording: its id 5 is someone else, its "B" is player 13 again.
    third = DayPart(
        "d/GX013495", _part({5: 0, 40: 1}, 5), Names({40: "B"}), {0: "orange", 1: "yellow"}
    )
    day = combine_day([first, second, third])
    ids = day.table["player_track"].astype(int)
    assert set(ids) == {803, 13, 5, 804}  # the other recording's 5 got a fresh id
    assert day.player_of_part[2] == {5: 804, 40: 13}
    assert day.team_of_part[1] == {0: 1, 1: 0}
    assert set(day.table["team"][ids == 803]) == {0.0}  # orange in all videos
    assert day.names.players == {803: "A", 13: "B"}
    assert day.names.teams == {0: "Đỏ"}
    t = day.table["time_s"]
    assert t.max() == 10 + GAP_S + 5 + GAP_S + 5
    assert len(np.unique(day.table["frame"])) == len(np.unique(t))
