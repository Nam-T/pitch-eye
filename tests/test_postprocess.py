from pathlib import Path

import numpy as np
import pytest

from pitch_eye.tracking.colors import torso_colors
from pitch_eye.tracking.stitch import StitchConfig, stitch_tracks
from pitch_eye.tracking.table import TrackTable, summarize_tracks
from pitch_eye.tracking.teams import NO_TEAM, classify_teams

FPS = 10.0
YELLOW = (-15.0, 55.0)  # Lab (a, b)
RED = (25.0, 22.0)


def _track(
    tid: int,
    t0: float,
    t1: float,
    start: tuple[float, float],
    end: tuple[float, float],
    ab: tuple[float, float] | None,
    conf: float = 0.9,
) -> dict[str, np.ndarray]:
    t = np.arange(t0, t1 + 1e-9, 1 / FPS)
    n = len(t)
    frac = np.linspace(0, 1, n)
    return {
        "frame": np.round(t * FPS),
        "time_s": t,
        "track_id": np.full(n, tid, dtype=float),
        "confidence": np.full(n, conf),
        "x_m": start[0] + frac * (end[0] - start[0]),
        "y_m": start[1] + frac * (end[1] - start[1]),
        "torso_sat": np.full(n, 0.7 if ab else 0.05),
        "torso_a": np.full(n, ab[0] if ab else np.nan),
        "torso_b": np.full(n, ab[1] if ab else np.nan),
    }


def _table(*tracks: dict[str, np.ndarray]) -> TrackTable:
    return TrackTable({k: np.concatenate([t[k] for t in tracks]) for k in tracks[0]})


def _scenario() -> TrackTable:
    return _table(
        _track(1, 0, 5, (10, 5), (15, 3), YELLOW),  # occluded at 5s ...
        _track(2, 6.5, 10, (16, 3), (20, 6), YELLOW),  # ... reappears 1.5s later, 1.4m away
        _track(3, 0, 10, (30, 15), (32, 14), RED),
        _track(4, 0, 4, (40, 10), (42, 10), RED),
        _track(5, 5, 10, (42, 11), (45, 10), YELLOW),  # near 4's end but other team: no join
        _track(6, 0, 10, (2, 15), (3, 14), None),  # goalkeeper without bib
        _track(7, 3, 3.3, (25, 25), (25, 25), RED, conf=0.4),  # junk flicker
        _track(8, 0, 4, (20, 20), (22, 20), YELLOW),
        _track(9, 14, 17, (22, 20), (24, 20), YELLOW),  # 10s after 8 ends: substitution?
    )


def test_teams_split_by_bib_color_and_no_bib() -> None:
    summaries = summarize_tracks(_scenario())
    teams, model = classify_teams(summaries)
    assert teams[1] == teams[2] == teams[5] == teams[8]
    assert teams[3] == teams[4] != teams[1]
    assert teams[6] == NO_TEAM
    assert set(model.names) == {"yellow", "red"} or len(set(model.names)) == 2


def test_stitch_joins_short_gap_same_team_only() -> None:
    summaries = summarize_tracks(_scenario())
    teams, _ = classify_teams(summaries)
    result = stitch_tracks(summaries, teams)
    assert result.player_track[2] == result.player_track[1] == 1
    assert result.player_track[5] == 5  # different team from 4: not joined
    assert result.player_track[9] == 9  # gap 8s > max_gap: possible substitution, not joined
    assert 7 in result.junk and 7 not in result.player_track
    assert [(lk.from_track, lk.to_track) for lk in result.links] == [(1, 2)]


def test_stitch_respects_running_speed() -> None:
    table = _table(
        _track(1, 0, 5, (10, 5), (15, 5), YELLOW),
        _track(2, 6, 10, (30, 5), (32, 5), YELLOW),  # 15m in 1s: impossible
        _track(3, 0, 10, (30, 20), (30, 20), RED),
    )
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    assert stitch_tracks(summaries, teams).links == []
    loose = StitchConfig(max_speed_mps=20.0)
    assert len(stitch_tracks(summaries, teams, loose).links) == 1


def test_classify_teams_needs_two_bib_tracks() -> None:
    summaries = summarize_tracks(_table(_track(1, 0, 5, (1, 1), (2, 2), None)))
    with pytest.raises(ValueError):
        classify_teams(summaries)


def test_track_table_csv_roundtrip(tmp_path: Path) -> None:
    table = _scenario().with_columns(team=np.zeros(len(_scenario())))
    path = tmp_path / "t.csv"
    table.write_csv(path)
    loaded = TrackTable.read_csv(path)
    assert set(loaded.columns) == set(table.columns)
    np.testing.assert_allclose(loaded["x_m"], table["x_m"], atol=1e-3)
    assert np.isnan(loaded["torso_a"]).sum() == np.isnan(table["torso_a"]).sum()


def test_torso_colors_detects_yellow_and_no_bib() -> None:
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:, :100] = (0, 220, 255)  # yellow (BGR)
    image[:, 100:] = (90, 90, 90)  # gray shirt
    feats = torso_colors(image, np.array([[10.0, 0, 90, 200], [110.0, 0, 190, 200]]))
    assert feats[0, 0] > 0.9 and feats[0, 2] > 40  # colored, high b (yellow)
    assert feats[1, 0] == 0 and np.isnan(feats[1, 1])


def test_render_video_writes_frames(tmp_path: Path) -> None:
    import cv2

    from pitch_eye.calibration import PitchTemplate
    from pitch_eye.viz.render import render_video, team_marks_factory

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (320, 180))
    for _ in range(20):
        writer.write(np.full((180, 320, 3), 60, dtype=np.uint8))
    writer.release()
    n = 6
    table = TrackTable(
        {
            "frame": np.array([2, 3, 4, 4, 5, 6], dtype=float),
            "x1": np.full(n, 10.0),
            "y1": np.full(n, 10.0),
            "x2": np.full(n, 30.0),
            "y2": np.full(n, 60.0),
            "x_m": np.full(n, 20.0),
            "y_m": np.full(n, 10.0),
            "team": np.array([0, 0, 1, -1, 1, 0], dtype=float),
            "player_track": np.array([1, 1, 2, 3, 2, 1], dtype=float),
        }
    )
    out = tmp_path / "out.mp4"
    written = render_video(
        video,
        table,
        PitchTemplate(50, 30, 3.6),
        out,
        team_marks_factory({0: (0, 0, 255), 1: (0, 255, 255)}),
        out_width=320,
    )
    assert written == 5 and out.is_file()
