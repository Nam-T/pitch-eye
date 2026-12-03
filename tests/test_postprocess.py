from pathlib import Path

import numpy as np
import pytest

from pitch_eye.tracking.colors import torso_colors
from pitch_eye.tracking.stitch import StitchConfig, StitchResult, stitch_tracks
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
        _track(8, 0, 4, (20, 20), (22, 29.8), YELLOW),  # walks off at the far sideline
        _track(9, 14, 17, (22, 29.8), (24, 20), YELLOW),  # 10s later, same spot: substitution?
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


# --- smart stitching: appearance decides long gaps and vetoes fast substitutions ---

N_PARTS, N_BINS = 4, 64


def _look(bin_a: int, bin_b: int | None = None, mix: float = 0.0) -> np.ndarray:
    """Appearance descriptor: each body part mostly in `bin_a`, a `mix` share in `bin_b`."""
    part = np.zeros(N_BINS)
    part[bin_a] = 1.0 - mix
    if bin_b is not None:
        part[bin_b] += mix
    return np.tile(part, N_PARTS)


def _stitch(table: TrackTable, looks: dict[int, np.ndarray]) -> StitchResult:
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    return stitch_tracks(summaries, teams, appearance=looks)


def _pairs(result: StitchResult) -> list[tuple[int, int]]:
    return sorted((lk.from_track, lk.to_track) for lk in result.links)


def _water_break() -> TrackTable:
    return _table(
        _track(1, 0, 10, (20, 10), (25, 0.2), YELLOW),  # walks off at the near sideline
        _track(2, 70, 80, (25, 0.2), (20, 10), YELLOW),  # back a minute later
        _track(3, 0, 80, (30, 15), (35, 15), RED),
        _track(4, 0, 80, (10, 20), (12, 20), YELLOW),  # teammate on the pitch throughout
    )


def test_long_gap_joined_when_same_person() -> None:
    looks = {1: _look(5), 2: _look(5, 6, 0.02), 3: _look(9), 4: _look(20)}
    result = _stitch(_water_break(), looks)
    assert _pairs(result) == [(1, 2)]
    assert result.links[0].tier == "long"


def test_long_gap_not_joined_when_different_person() -> None:
    looks = {1: _look(5), 2: _look(30), 3: _look(9), 4: _look(20)}
    assert _pairs(_stitch(_water_break(), looks)) == []


def test_long_gap_needs_appearance() -> None:
    assert _pairs(_stitch(_water_break(), {})) == []


def test_fast_substitution_is_vetoed_by_appearance() -> None:
    table = _table(
        _track(1, 0, 10, (25, 5), (25, 0.2), YELLOW),  # leaves at the sideline ...
        _track(2, 11, 20, (25, 0.2), (25, 5), YELLOW),  # ... teammate in the same bib, 1s later
        _track(3, 0, 20, (30, 15), (35, 15), RED),
    )
    assert _pairs(_stitch(table, {1: _look(5), 2: _look(40), 3: _look(9)})) == []
    assert _pairs(_stitch(table, {1: _look(5), 2: _look(5), 3: _look(9)})) == [(1, 2)]
    assert _pairs(_stitch(table, {})) == [(1, 2)]  # unknown appearance: position decides


def test_ambiguous_long_gap_is_left_alone() -> None:
    table = _table(
        _track(1, 0, 10, (20, 10), (25, 0.2), YELLOW),
        _track(2, 60, 70, (25, 0.2), (20, 10), YELLOW),
        _track(3, 61, 70, (24, 0.2), (20, 12), YELLOW),  # two look-alikes come back
        _track(4, 0, 70, (30, 15), (35, 15), RED),
    )
    close_twins = {1: _look(5), 2: _look(5, 6, 0.05), 3: _look(5, 6, 0.06), 4: _look(9)}
    assert _pairs(_stitch(table, close_twins)) == []
    clear = {1: _look(5), 2: _look(5, 6, 0.05), 3: _look(5, 6, 0.6), 4: _look(9)}
    assert _pairs(_stitch(table, clear)) == [(1, 2)]


def test_sideline_spectator_is_not_a_player() -> None:
    table = _table(
        _track(1, 0, 20, (20, 10), (25, 12), YELLOW),
        _track(2, 0, 20, (30, 15), (35, 15), RED),
        _track(3, 0, 20, (20, -2), (28, -2.5), YELLOW),  # cheering behind the near sideline
    )
    result = _stitch(table, {})
    assert result.sideline == [3]
    assert 3 not in result.player_track


def test_chain_appearance_pools_fragments() -> None:
    table = _table(
        _track(1, 0, 10, (20, 10), (24, 10), YELLOW),
        _track(2, 11, 20, (25, 10), (25, 0.2), YELLOW),  # unknown look, joined by position
        _track(3, 80, 90, (25, 0.2), (20, 10), YELLOW),
        _track(4, 0, 90, (30, 15), (35, 15), RED),
    )
    result = _stitch(table, {1: _look(5), 3: _look(5), 4: _look(9)})
    assert _pairs(result) == [(1, 2), (2, 3)]
    assert result.player_track[3] == 1


# --- goalkeeper kits and ID switches ---

BLUE_KEEPER = (-6.0, -10.0)  # saturated kit, far from both bib colors


def test_colored_non_bib_kit_is_not_forced_into_a_team() -> None:
    players = [  # 6 bibs per team, as in a 7-a-side match
        _track(i, 0, 5, (4.0 * i, 5), (4.0 * i + 1, 5), YELLOW if i <= 6 else RED)
        for i in range(1, 13)
    ]
    table = _table(*players, _track(13, 0, 5, (48, 15), (49, 15), BLUE_KEEPER))
    teams, model = classify_teams(summarize_tracks(table))
    assert teams[13] == NO_TEAM
    assert len({teams[i] for i in range(1, 7)}) == 1
    assert len({teams[i] for i in range(7, 13)}) == 1
    assert teams[1] != teams[7]
    assert model.nearest(np.array(BLUE_KEEPER)) in (0, 1)  # per-frame vote: no limit


def _switch_table(flip_s: float) -> TrackTable:
    """Track 1 follows a yellow player, then (from 5s) a red one for `flip_s` seconds."""
    yellow = _track(1, 0, 5, (10, 10), (15, 10), YELLOW)
    red = _track(1, 5.1, 5.1 + flip_s, (15.5, 10), (16, 12), RED)
    after = _track(1, 5.2 + flip_s, 12, (16, 12), (20, 12), YELLOW)
    others = (
        _track(2, 0, 12, (30, 20), (32, 20), RED),
        _track(3, 0, 12, (40, 5), (42, 5), YELLOW),
    )
    return _table(yellow, red, after, *others)


def _with_boxes(table: TrackTable) -> TrackTable:
    """Non-touching boxes (one column per track) so no frame abstains for contact."""
    x1 = table["track_id"] * 100.0
    return table.with_columns(
        x1=x1, y1=np.zeros(len(table)), x2=x1 + 20, y2=np.full(len(table), 60.0)
    )


def test_split_cuts_a_switch_to_the_other_team() -> None:
    from pitch_eye.tracking.split import split_tracks

    table = _with_boxes(
        _table(
            _track(1, 0, 5, (10, 10), (15, 10), YELLOW),
            _track(1, 5.1, 12, (15.5, 10), (20, 12), RED),
            _track(2, 0, 12, (30, 20), (32, 20), RED),
            _track(3, 0, 12, (40, 5), (42, 5), YELLOW),
        )
    )
    _, model = classify_teams(summarize_tracks(table))
    cut, splits = split_tracks(table, model)
    assert [(s.track_id, round(s.time_s, 1)) for s in splits] == [(1, 5.0)]
    ids = cut["track_id"]
    assert set(ids[cut["time_s"] < 5]) >= {1.0} and splits[0].new_track_id in set(ids)
    assert np.all(
        ids[(table["track_id"] == 1) & (table["time_s"] > 5.05)] == splits[0].new_track_id
    )


def test_split_ignores_a_short_flip() -> None:
    from pitch_eye.tracking.split import split_tracks

    table = _with_boxes(_switch_table(flip_s=1.0))  # opponent crossing in front
    _, model = classify_teams(summarize_tracks(table))
    assert split_tracks(table, model)[1] == []
    long_flip = _with_boxes(_switch_table(flip_s=3.0))  # tracker followed him: switch
    _, model = classify_teams(summarize_tracks(long_flip))
    assert len(split_tracks(long_flip, model)[1]) == 2


def test_split_ignores_touching_boxes() -> None:
    from pitch_eye.tracking.split import split_tracks

    table = _table(
        _track(1, 0, 5, (10, 10), (15, 10), YELLOW),
        _track(1, 5.1, 12, (15.5, 10), (20, 12), RED),
        _track(2, 0, 12, (30, 20), (32, 20), RED),
        _track(3, 0, 12, (40, 5), (42, 5), YELLOW),
    )
    n = len(table)
    same_box = table.with_columns(
        x1=np.zeros(n), y1=np.zeros(n), x2=np.full(n, 20.0), y2=np.full(n, 60.0)
    )  # every box overlaps every other: no frame may vote
    _, model = classify_teams(summarize_tracks(same_box))
    assert split_tracks(same_box, model)[1] == []


# --- nobody disappears in the middle of the pitch; duplicate boxes on one player ---


def test_lost_and_found_mid_pitch_joins_despite_appearance() -> None:
    mid = _table(
        _track(1, 0, 10, (15, 15), (20, 15), YELLOW),  # back to the camera after this
        _track(2, 11.5, 20, (24, 15), (30, 15), YELLOW),
        _track(3, 0, 20, (30, 25), (35, 25), RED),
    )
    # Back to the camera: the look drifts (0.40) past what an 11.5s gap needs (0.30).
    looks = {1: _look(5), 2: _look(5, 40, 0.3), 3: _look(9)}
    result = _stitch(mid, looks)
    assert _pairs(result) == [(1, 2)]
    assert result.links[0].interior

    at_line = _table(  # a different person, at the sideline: a substitution
        _track(1, 0, 10, (15, 5), (20, 0.5), YELLOW),
        _track(2, 11.5, 20, (24, 0.5), (30, 5), YELLOW),
        _track(3, 0, 20, (30, 25), (35, 25), RED),
    )
    assert _pairs(_stitch(at_line, {1: _look(5), 2: _look(40), 3: _look(9)})) == []


def test_looking_back_undoes_a_blind_join_of_two_people() -> None:
    """Position alone joined two people in a crowd; the whole chain shows the mistake."""
    table = _table(
        _track(1, 0, 10, (15, 15), (20, 15), YELLOW),
        _track(2, 10.5, 20, (21, 15), (25, 15), YELLOW),  # no appearance: joined by position
        _track(3, 20.5, 30, (25.5, 15), (30, 15), YELLOW),  # ... then clearly someone else
        _track(4, 0, 30, (30, 25), (35, 25), RED),
    )
    result = _stitch(table, {1: _look(5), 3: _look(40), 4: _look(9)})
    assert result.player_track[1] != result.player_track[3]
    assert [(r.from_track, r.to_track) for r in result.reviewed] in ([(1, 2)], [(2, 3)])


def test_interior_rule_does_not_join_blind_over_a_long_gap() -> None:
    table = _table(
        _track(1, 0, 10, (15, 15), (20, 15), YELLOW),
        _track(2, 16, 20, (24, 15), (30, 15), YELLOW),  # 6s later, no appearance known
        _track(3, 0, 20, (30, 25), (35, 25), RED),
    )
    assert _pairs(_stitch(table, {1: _look(5), 3: _look(9)})) == []


def test_mid_pitch_rule_still_needs_running_speed() -> None:
    far = _table(
        _track(1, 0, 10, (10, 15), (12, 15), YELLOW),
        _track(2, 11, 20, (40, 15), (42, 15), YELLOW),  # 28m in 1s
        _track(3, 0, 20, (30, 25), (35, 25), RED),
    )
    assert _pairs(_stitch(far, {})) == []


def _alternating(host_every: int, dup_offset: int) -> TrackTable:
    """Host track 1 over 10s; track 2 (4-7s, 1m away) has rows on frames offset from 1's."""
    host = _track(1, 0, 10, (10, 10), (20, 10), YELLOW)
    keep = (np.round(host["time_s"] * FPS).astype(int) % host_every) == 0
    host = {k: v[keep] for k, v in host.items()}
    dup = _track(2, 4, 7, (14, 11), (17, 11), YELLOW)
    on = (np.round(dup["time_s"] * FPS).astype(int) % host_every) == dup_offset
    dup = {k: v[on] for k, v in dup.items()}
    return _table(host, dup, _track(3, 0, 10, (30, 20), (31, 20), RED))


def test_duplicate_box_is_folded_into_its_player() -> None:
    from pitch_eye.tracking.duplicates import find_duplicates, fold_duplicates

    table = _alternating(host_every=2, dup_offset=1)  # the two ids take turns
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    dups = find_duplicates(table, summaries, teams)
    assert [(d.track_id, d.host_track) for d in dups] == [(2, 1)]
    folded = fold_duplicates(table, dups)
    assert set(folded["track_id"].astype(int)) == {1, 3}
    assert len(folded) == len(table)  # no frame had both boxes


def test_teammate_side_by_side_is_not_a_duplicate() -> None:
    from pitch_eye.tracking.duplicates import find_duplicates

    table = _alternating(host_every=1, dup_offset=0)  # both detected in the same frames
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    assert find_duplicates(table, summaries, teams) == []


def _boxes_from_pitch(table: TrackTable) -> TrackTable:
    """Image boxes that follow the pitch position (20 px per metre, 20 px wide)."""
    x1 = table["x_m"] * 20.0
    return table.with_columns(
        x1=x1, y1=np.zeros(len(table)), x2=x1 + 20, y2=np.full(len(table), 60.0)
    )


def _handover_table(offset_m: float) -> TrackTable:
    """Track 1 runs 0-5s; track 2 appears at 4s `offset_m` beside it and runs on to 10s."""
    old = _track(1, 0, 5, (10, 10), (15, 10), YELLOW)
    new = _track(2, 4, 10, (14 + offset_m, 10), (20 + offset_m, 10), YELLOW)
    return _boxes_from_pitch(_table(old, new, _track(3, 0, 10, (30, 20), (31, 20), RED)))


def _handovers(table: TrackTable) -> list[tuple[int, int]]:
    from pitch_eye.tracking.duplicates import find_handovers

    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    return [(h.track_id, h.original_track) for h in find_handovers(table, summaries, teams)]


def test_new_id_on_the_same_player_goes_back_to_the_original_id() -> None:
    from pitch_eye.tracking.duplicates import find_handovers, merge_handovers

    table = _handover_table(offset_m=0.1)
    assert _handovers(table) == [(2, 1)]
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    merged = merge_handovers(table, find_handovers(table, summaries, teams))
    ids = merged["track_id"].astype(int)
    assert set(ids) == {1, 3}
    frames = merged["frame"][ids == 1]
    assert len(frames) == len(np.unique(frames))  # one row per frame for the player
    assert merged["time_s"][ids == 1].max() == pytest.approx(10)


def test_teammate_passing_by_does_not_take_the_id() -> None:
    assert _handovers(_handover_table(offset_m=1.5)) == []


def test_handover_with_hidden_feet_is_found_by_box_overlap() -> None:
    """Far side: the old box shrinks (feet hidden), its foot point lands 3m off."""
    table = _handover_table(offset_m=0.0)
    old = (table["track_id"] == 1) & (table["time_s"] >= 4)
    y_m = np.where(old, table["y_m"] + 3.0, table["y_m"])
    y2 = np.where(old, 40.0, table["y2"])  # same box top, shorter: still overlaps
    table = table.with_columns(y_m=y_m, y2=y2)
    assert _handovers(table) == [(2, 1)]


def test_short_unsure_track_is_junk() -> None:
    """Short tracks the detector is unsure of were boxes around two players at once."""
    from pitch_eye.tracking.stitch import is_junk

    cfg = StitchConfig()
    unsure, sure = (
        summarize_tracks(_table(_track(1, 0, 1.7, (10, 10), (12, 10), YELLOW, conf=c)))[1]
        for c in (0.55, 0.7)
    )
    assert is_junk(unsure, cfg)
    assert not is_junk(sure, cfg)
    long_unsure = summarize_tracks(_table(_track(1, 0, 6, (10, 10), (12, 10), YELLOW, conf=0.55)))
    assert not is_junk(long_unsure[1], cfg)


def test_team_on_crowded_frames_only_is_unsure() -> None:
    """A red player pressed against a yellow one reads yellow: no clear frame, no team."""
    from pitch_eye.tracking.split import vote_teams
    from pitch_eye.tracking.teams import UNSURE_TEAM

    table = _with_boxes(_scenario())
    pressed = _with_boxes(_table(_track(3, 2, 3.5, (30, 15), (31, 15), YELLOW)))
    pressed = pressed.with_columns(track_id=np.full(len(pressed), 10.0))  # boxes on track 3's
    table = TrackTable({k: np.concatenate([table[k], pressed[k]]) for k in table.columns})
    summaries = summarize_tracks(table)
    teams, model = classify_teams(summaries)
    assert teams[10] == teams[1]  # the median torso says yellow ...
    voted = vote_teams(table, model, summaries)
    assert voted[10] == UNSURE_TEAM  # ... but no frame of it was clear
    assert voted[1] == teams[1] and voted[3] == teams[3]
    assert voted[6] == NO_TEAM  # the keeper: clear frames, no bib


def test_bib_washed_out_by_light_is_not_a_keeper() -> None:
    """Half the frames read 'no color' under a floodlight: unsure, not 'no bib'."""
    from pitch_eye.tracking.split import vote_teams
    from pitch_eye.tracking.teams import UNSURE_TEAM

    table = _with_boxes(_scenario())
    rows = _track(11, 0, 3, (45, 25), (46, 25), YELLOW)
    rows["torso_sat"][::2] = 0.02
    lit = _with_boxes(_table(rows))
    table = TrackTable({k: np.concatenate([table[k], lit[k]]) for k in table.columns})
    summaries = summarize_tracks(table)
    _, model = classify_teams(summaries)
    assert vote_teams(table, model, summaries)[11] == UNSURE_TEAM


def test_pale_shirt_that_reads_yellow_now_and_then_is_not_a_bib() -> None:
    """A white goalkeeper shirt under floodlights: pale in most frames (no vote), faintly
    yellow in a few. Those few must not make it a yellow bib."""
    from pitch_eye.tracking.split import vote_teams
    from pitch_eye.tracking.teams import UNSURE_TEAM

    table = _with_boxes(_scenario())
    rows = _track(12, 0, 3, (2, 15), (3, 15), YELLOW)
    rows["torso_sat"][:] = 0.15  # pale: neither a bib nor clearly colorless
    rows["torso_sat"][::4] = 0.3  # a quarter of the frames turn yellow
    pale = _with_boxes(_table(rows))
    table = TrackTable({k: np.concatenate([table[k], pale[k]]) for k in table.columns})
    summaries = summarize_tracks(table)
    teams, model = classify_teams(summaries)
    voted = vote_teams(table, model, summaries)
    assert voted[12] == UNSURE_TEAM
    assert voted[1] == teams[1] and voted[3] == teams[3]  # real bibs keep their team


def test_unsure_track_takes_the_team_of_its_chain() -> None:
    from pitch_eye.tracking.teams import UNSURE_TEAM

    table = _table(
        _track(1, 0, 5, (10, 10), (15, 10), RED),
        _track(2, 5.2, 6.7, (15.3, 10), (16, 10), YELLOW),  # read yellow while pressed
        _track(3, 6.9, 12, (16.2, 10), (20, 10), RED),
        _track(4, 0, 12, (30, 20), (31, 20), YELLOW),
    )
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    teams[2] = UNSURE_TEAM
    result = stitch_tracks(summaries, teams, StitchConfig())
    assert result.player_track[2] == result.player_track[3] == 1
    assert result.team[1] == teams[1] != teams[4]


def test_unsure_track_never_joins_both_teams() -> None:
    from pitch_eye.tracking.teams import UNSURE_TEAM

    table = _table(
        _track(1, 0, 5, (10, 10), (15, 10), RED),
        _track(2, 5.2, 6.7, (15.3, 10), (16, 10), YELLOW),
        _track(3, 6.9, 12, (16.2, 10), (20, 10), YELLOW),  # the next part is yellow
        _track(4, 0, 12, (30, 20), (31, 20), RED),
        _track(5, 0, 12, (40, 5), (41, 5), YELLOW),
    )
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    teams[2] = UNSURE_TEAM
    result = stitch_tracks(summaries, teams, StitchConfig())
    assert result.player_track[1] != result.player_track[3]
    for player, team in result.team.items():
        members = [t for t, p in result.player_track.items() if p == player]
        assert {teams[m] for m in members} - {UNSURE_TEAM} <= {team}


def test_stray_rows_after_a_gap_are_trimmed() -> None:
    from pitch_eye.tracking.split import trim_stray_ends

    main = _track(1, 0, 5, (10, 10), (15, 10), YELLOW)
    stray = _track(1, 5.8, 5.8, (25, 20), (25, 20), YELLOW)  # one row, 0.8s later
    table, dropped = trim_stray_ends(_table(main, stray))
    assert dropped == 1
    assert table["time_s"].max() == pytest.approx(5)
    _, none = trim_stray_ends(_table(main))
    assert none == 0


def test_track_revived_after_a_gap_gets_a_new_id() -> None:
    """ByteTrack revives a lost track on whoever stands near: stitching must decide again."""
    from pitch_eye.tracking.split import split_at_gaps

    rows = _table(
        _track(1, 0, 3, (10, 10), (12, 10), YELLOW),
        _track(1, 3.8, 6, (20, 10), (22, 10), YELLOW),  # 0.8s later, someone else?
        _track(2, 0, 6, (30, 20), (31, 20), RED),
    )
    table, cuts = split_at_gaps(rows)
    assert cuts == 1
    ids = table["track_id"].astype(int)
    assert set(ids[table["time_s"] < 3.5]) == {1, 2}
    revived = ids[(table["time_s"] > 3.5) & (table["x_m"] < 25)]
    assert set(revived) == {3}
    _, none = split_at_gaps(_table(_track(1, 0, 3, (10, 10), (12, 10), YELLOW)))
    assert none == 0


def test_handover_found_by_the_head_when_boxes_differ_in_size() -> None:
    """Old box hugs the torso, new box takes the legs too: low IoU, feet 3m apart, same head."""
    table = _handover_table(offset_m=0.0)
    old = (table["track_id"] == 1) & (table["time_s"] >= 4)
    y_m = np.where(old, table["y_m"] + 3.0, table["y_m"])
    y2 = np.where(old, 20.0, table["y2"])  # a third of the height: IoU ~0.33
    table = table.with_columns(y_m=y_m, y2=y2)
    assert _handovers(table) == [(2, 1)]
    shifted = table.with_columns(  # same sizes, heads a box width apart: another player
        x1=np.where(old, table["x1"] + 20, table["x1"]),
        x2=np.where(old, table["x2"] + 20, table["x2"]),
    )
    assert _handovers(shifted) == []


def test_new_id_of_unsure_team_does_not_take_over() -> None:
    """A box of unknown kit on the player was a box around two people: not a handover."""
    from pitch_eye.tracking.duplicates import find_handovers
    from pitch_eye.tracking.teams import UNSURE_TEAM

    table = _handover_table(offset_m=0.1)
    summaries = summarize_tracks(table)
    teams, _ = classify_teams(summaries)
    teams[2] = UNSURE_TEAM
    assert find_handovers(table, summaries, teams) == []
