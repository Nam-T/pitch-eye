from pathlib import Path

import numpy as np
import pytest

from pitch_eye.analytics.heatmap import occupancy
from pitch_eye.analytics.report import TeamInfo, analyze
from pitch_eye.analytics.shape import average_positions, team_shape
from pitch_eye.analytics.stats import player_stats
from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import UNSURE_TEAM

FPS = 30.0
PITCH = PitchTemplate(50.0, 30.0)


def _player(
    player: int,
    team: int,
    speeds: list[tuple[float, float]],
    start: tuple[float, float] = (5.0, 10.0),
    filled_from: float | None = None,
) -> dict[str, np.ndarray]:
    """A player running along x: (seconds, m/s) segments."""
    v = np.concatenate([np.full(round(s * FPS), sp) for s, sp in speeds])
    t = np.arange(len(v)) / FPS
    x = start[0] + np.concatenate([[0.0], np.cumsum(v[:-1] / FPS)])
    filled = np.zeros(len(t))
    if filled_from is not None:
        filled[t >= filled_from] = 1
    return {
        "frame": np.arange(len(t), dtype=float),
        "time_s": t,
        "player_track": np.full(len(t), float(player)),
        "team": np.full(len(t), float(team)),
        "x_m": x,
        "y_m": np.full(len(t), start[1]),
        "speed_mps": v,
        "filled": filled,
    }


def _table(*parts: dict[str, np.ndarray]) -> TrackTable:
    return TrackTable({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def test_distance_speed_zones_and_efforts() -> None:
    # 10s walking 1.5 m/s, 3s sprint 7.5 m/s, 10s jogging 3 m/s, 0.5s burst 6 m/s, 5s walk
    table = _table(_player(1, 0, [(10, 1.5), (3, 7.5), (10, 3.0), (0.5, 6.0), (5, 1.5)]))
    (s,) = player_stats(table)
    assert s.distance_m == pytest.approx(15 + 22.5 + 30 + 3 + 7.5, abs=0.5)
    assert s.time_on_pitch_s == pytest.approx(28.5, abs=0.1)
    assert s.top_speed_mps == pytest.approx(7.5, abs=0.05)
    assert s.zone_distance_m["sprinting"] == pytest.approx(22.5, abs=0.5)
    assert s.zone_distance_m["jogging"] == pytest.approx(30, abs=0.5)
    assert s.sprints == 1 and s.high_speed_runs == 1  # the 0.5s burst is too short
    assert s.detected_share == 1.0 and s.inferred_distance_m == 0.0


def test_inferred_part_is_reported_and_not_used_for_top_speed() -> None:
    # Detected at 2 m/s; then a "fast" stretch that is only an estimate.
    table = _table(_player(1, 0, [(10, 2.0), (5, 7.0)], filled_from=10.0))
    (s,) = player_stats(table)
    assert s.inferred_distance_m == pytest.approx(35, abs=0.5)
    assert s.detected_share == pytest.approx(10 / 15, abs=0.01)
    # A best 1s window may hold at most 20% inferred frames: 0.8 * 2 + 0.2 * 7 = 3 m/s.
    assert 2.0 <= s.top_speed_mps <= 3.0 + 1e-6


def test_unsure_boxes_have_no_stats() -> None:
    table = _table(_player(1, 0, [(5, 2.0)]), _player(2, UNSURE_TEAM, [(5, 2.0)]))
    assert [s.player for s in player_stats(table)] == [1]


def test_heatmap_keeps_the_time_on_the_pitch() -> None:
    table = _table(_player(1, 0, [(20, 2.0)], start=(5, 0.5)))  # along the near line
    heat = occupancy(table, np.ones(len(table), dtype=bool), PITCH)
    assert heat.total_s == pytest.approx(20, abs=0.1)
    assert heat.seconds[:6].sum() > 0.9 * heat.total_s  # stays near y = 0


def test_team_shape_and_average_positions() -> None:
    parts = [_player(p, 0, [(40, 0.0)], start=(5.0 * p, 3.0 * p)) for p in range(1, 7)]
    table = _table(*parts, _player(9, 0, [(10, 0.0)], start=(40, 20)))  # a late substitute
    shape = team_shape(table, 0)
    # Frames with 7 players on (substitute too) are skipped; inner spread of 2nd..5th.
    assert len(shape.time_s) == round(30 * FPS)
    assert shape.summary()["length_m"] == pytest.approx(15)
    assert shape.summary()["width_m"] == pytest.approx(9)
    assert sorted(p.player for p in average_positions(table)) == [1, 2, 3, 4, 5, 6]


def test_report_writes_every_file(tmp_path: Path) -> None:
    table = _table(_player(1, 0, [(40, 2.0)]), _player(2, 1, [(40, 3.0)], start=(5, 20)))
    teams = {0: TeamInfo("orange bib", (0, 80, 255)), 1: TeamInfo("yellow bib", (0, 255, 255))}
    analyze(table, PITCH, teams, tmp_path, log=lambda _: None)
    for name in ("players.csv", "analysis.json", "team_shape.csv", "report.html"):
        assert (tmp_path / name).is_file()
    assert (tmp_path / "heatmaps" / "player_1.png").is_file()
    assert (tmp_path / "positions_team_1.png").is_file()


def test_names_file_gives_players_and_teams_their_names(tmp_path: Path) -> None:
    from pitch_eye.analytics.names import load_names
    from pitch_eye.tracking.teams import NO_TEAM

    path = tmp_path / "names.json"
    path.write_text('{"teams": {"0": "Đỏ"}, "players": {"3": "đại"}}', encoding="utf-8")
    names = load_names(path)
    assert names.player(3, 1) == "đại"
    assert names.player(7, 0) == "#7"
    assert names.player(9, NO_TEAM) == "#9 (thủ môn)"
    assert names.team(0, "orange bib") == "Đỏ" and names.team(1, "yellow bib") == "yellow bib"
    path.write_text('{"players": {"three": "đại"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="not an id"):
        load_names(path)


def test_ranking_pdf_sorts_and_keeps_vietnamese_names(tmp_path: Path) -> None:
    pypdf = pytest.importorskip("pypdf")
    from pitch_eye.analytics.names import Names
    from pitch_eye.analytics.pdf import write_ranking_pdf

    table = _table(
        _player(1, 0, [(60, 2.0)]),  # longer distance, never fast
        _player(2, 1, [(50, 1.0), (10, 6.0)], start=(5, 20)),  # shorter, but runs fast
    )
    stats = player_stats(table)
    path = tmp_path / "ranking.pdf"
    names = Names(players={1: "lê hiếu", 2: "đoàn hữu thành"}, teams={0: "Đỏ", 1: "Vàng"})
    write_ranking_pdf(path, stats, names, {}, {0: (0, 0, 255)})
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(path)).pages)
    distance, speed = text.split("2. Chạy tốc độ cao")
    assert distance.index("lê hiếu") < distance.index("đoàn hữu thành")
    assert speed.index("đoàn hữu thành") < speed.index("lê hiếu")
    assert "1:00" in text  # minutes on the pitch, in every table
