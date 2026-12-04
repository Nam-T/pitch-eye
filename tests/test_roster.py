import numpy as np
import pytest

from pitch_eye.tracking.appearance import RowSamples
from pitch_eye.tracking.roster import (
    Carried,
    RosterConfig,
    Substitution,
    _End,
    _Node,
    _Path,
    _repair,
    assign_roster,
    one_box_per_player,
)
from pitch_eye.tracking.stitch import StitchResult
from pitch_eye.tracking.table import TrackTable, summarize_tracks
from pitch_eye.tracking.teams import NO_TEAM, UNSURE_TEAM

FPS = 10.0
N_DIMS = 64


def _track(
    tid: int, t0: float, t1: float, start: tuple[float, float], end: tuple[float, float]
) -> dict[str, np.ndarray]:
    t = np.arange(t0, t1 + 1e-9, 1 / FPS)
    frac = np.linspace(0, 1, len(t))
    return {
        "frame": np.round(t * FPS),
        "time_s": t,
        "track_id": np.full(len(t), tid, dtype=float),
        "confidence": np.full(len(t), 0.9),
        "x_m": start[0] + frac * (end[0] - start[0]),
        "y_m": start[1] + frac * (end[1] - start[1]),
        "torso_sat": np.full(len(t), 0.7),
        "torso_a": np.full(len(t), -15.0),
        "torso_b": np.full(len(t), 55.0),
    }


def _table(*tracks: dict[str, np.ndarray]) -> TrackTable:
    return TrackTable({k: np.concatenate([t[k] for t in tracks]) for k in tracks[0]})


def _each_alone(table: TrackTable, team: int = 1) -> StitchResult:
    ids = sorted({int(t) for t in table["track_id"]})
    return StitchResult({t: t for t in ids}, {t: team for t in ids}, [], [], [])


def _players(result: StitchResult) -> list[list[int]]:
    chains: dict[int, list[int]] = {}
    for t, p in result.player_track.items():
        chains.setdefault(p, []).append(t)
    return sorted(sorted(c) for c in chains.values())


def test_pieces_split_into_exactly_the_players_on_the_pitch() -> None:
    table = _table(
        _track(1, 0, 20, (10, 10), (15, 10)),  # player A ...
        _track(2, 22, 60, (16, 10), (20, 12)),  # ... lost for 2s, then back
        _track(3, 0, 35, (30, 20), (32, 20)),  # player B ...
        _track(4, 40, 60, (33, 21), (35, 20)),  # ... and back after 5s
        _track(5, 10, 18, (25, 15), (26, 15)),  # a box while A and B are both seen
    )
    summaries = summarize_tracks(table)
    out = assign_roster(_each_alone(table), summaries, table, None, RosterConfig(60.0, 2))
    assert _players(out.result) == [[1, 2], [3, 4]]
    assert out.dropped == [5]  # fits no player: both were on the map then
    assert set(out.result.team.values()) == {1}


def test_a_piece_too_far_to_reach_is_not_joined() -> None:
    table = _table(
        _track(1, 0, 20, (2, 10), (3, 10)),
        _track(2, 21, 40, (45, 10), (46, 10)),  # 42m in 1s: someone else
    )
    summaries = summarize_tracks(table)
    out = assign_roster(_each_alone(table), summaries, table, None, RosterConfig(40.0, 2))
    assert _players(out.result) == [[1], [2]]


def test_appearance_decides_between_two_reachable_players() -> None:
    rng = np.random.default_rng(0)
    table = _table(
        _track(1, 0, 40, (20, 10), (24, 15)),  # A
        _track(2, 0, 40, (22, 16), (24, 17)),  # B, beside A
        _track(3, 43, 60, (25, 16), (26, 16)),  # one of them, back after 3s
        _track(4, 43, 60, (23, 13), (22, 12)),  # the other
    )
    looks = {1: 3, 2: 30, 3: 30, 4: 3}  # 3 looks like B, 4 like A
    tids = table["track_id"].astype(int)
    rows = np.arange(len(table))
    desc = rng.random((len(rows), N_DIMS)) * 0.3
    desc[rows, [looks[int(t)] for t in tids]] += 2.0
    desc /= desc.sum(axis=1, keepdims=True)
    samples = RowSamples(rows, desc, np.ones(len(rows)))
    summaries = summarize_tracks(table)
    cfg = RosterConfig(60.0, 2, min_gallery_s=30.0)
    out = assign_roster(_each_alone(table), summaries, table, samples, cfg)
    assert _players(out.result) == [[1, 4], [2, 3]]


def test_pale_unsure_pieces_compete_for_a_goalkeeper_place() -> None:
    keeper = _track(1, 0, 30, (2, 15), (3, 15))
    pale = _track(2, 31, 60, (3, 15), (2, 14))
    pale["torso_sat"][:] = 0.1  # a white shirt: never read as a bib
    other = _track(3, 0, 60, (48, 15), (47, 15))  # the goalkeeper at the other end
    keeper["torso_sat"][:] = 0.0
    other["torso_sat"][:] = 0.0
    table = _table(keeper, pale, other)
    summaries = summarize_tracks(table)
    result = StitchResult({1: 1, 2: 2, 3: 3}, {1: NO_TEAM, 2: UNSURE_TEAM, 3: NO_TEAM}, [], [], [])
    out = assign_roster(result, summaries, table, None, RosterConfig(60.0, 6, no_bib_size=2))
    assert _players(out.result) == [[1, 2], [3]]
    assert out.result.team[1] == NO_TEAM


def test_one_box_per_player_keeps_the_more_confident_row() -> None:
    a = _track(1, 0, 1, (10, 10), (10, 10))
    b = _track(2, 0.5, 2, (10, 10), (11, 10))
    b["confidence"][:] = 0.95
    table = _table(a, b)
    table = table.with_columns(player_track=np.full(len(table), 7.0))
    kept, removed = one_box_per_player(table)
    assert removed == 6  # frames 5..10 were in both
    frames = kept["frame"]
    assert len(np.unique(frames)) == len(frames)
    shared = (frames >= 5) & (frames <= 10)
    assert (kept["track_id"][shared] == 2).all()


def test_a_substitution_ends_one_player_and_starts_another() -> None:
    table = _table(
        _track(1, 0, 60, (10, 10), (12, 10)),  # plays throughout
        _track(2, 0, 28, (30, 15), (25, 1)),  # goes off at the line around 30s
        _track(3, 33, 60, (26, 1), (35, 12)),  # comes on there: someone else
        _track(4, 40, 60, (11, 12), (13, 12)),  # a box near player 1 while seen
    )
    summaries = summarize_tracks(table)
    subs = (Substitution(1, 30.0),)
    out = assign_roster(
        _each_alone(table), summaries, table, None, RosterConfig(60.0, 2, subs=subs)
    )
    assert _players(out.result) == [[1], [2], [3]]
    assert out.dropped == [4]
    p2, p3 = out.result.player_track[2], out.result.player_track[3]
    assert out.on_pitch[p2] == [(-np.inf, 28.0)]
    assert out.on_pitch[p3] == [(33.0, np.inf)]


def test_without_the_substitution_the_newcomer_continues_the_leaver() -> None:
    table = _table(
        _track(1, 0, 60, (10, 10), (12, 10)),
        _track(2, 0, 28, (30, 15), (25, 1)),
        _track(3, 33, 60, (26, 1), (35, 12)),
    )
    summaries = summarize_tracks(table)
    out = assign_roster(_each_alone(table), summaries, table, None, RosterConfig(60.0, 2))
    assert _players(out.result) == [[1], [2, 3]]


def test_a_player_on_at_one_substitution_and_off_at_the_next() -> None:
    table = _table(
        _track(1, 0, 90, (10, 10), (12, 10)),
        _track(2, 0, 28, (30, 15), (25, 1)),  # off at 30
        _track(3, 32, 58, (25, 1), (24, 1)),  # on at 30, off at 60
        _track(4, 62, 90, (24, 1), (30, 12)),  # on at 60
    )
    summaries = summarize_tracks(table)
    subs = (Substitution(1, 30.0), Substitution(1, 60.0))
    out = assign_roster(
        _each_alone(table), summaries, table, None, RosterConfig(90.0, 2, subs=subs)
    )
    assert _players(out.result) == [[1], [2], [3], [4]]
    p3 = out.result.player_track[3]
    assert out.on_pitch[p3][0] == pytest.approx((32.0, 58.0))


def test_coloured_unsure_pieces_are_dropped() -> None:
    table = _table(_track(1, 0, 60, (10, 10), (12, 10)), _track(2, 20, 23, (11, 10), (12, 10)))
    summaries = summarize_tracks(table)
    result = StitchResult({1: 1, 2: 2}, {1: 1, 2: UNSURE_TEAM}, [], [], [])
    out = assign_roster(result, summaries, table, None, RosterConfig(60.0, 6))
    assert out.dropped == [2]
    assert set(out.result.player_track) == {1}


def test_players_carried_from_the_previous_video_keep_their_ids() -> None:
    # Two players; at the start their first pieces are short and swapped in time order.
    table = _table(
        _track(1, 0, 3, (20, 10), (21, 10)),  # A, where A ended the last video
        _track(2, 0, 3, (30, 20), (31, 20)),  # B
        _track(3, 4, 60, (31, 20), (35, 20)),  # B again
        _track(4, 4, 60, (21, 10), (25, 10)),  # A again
    )
    summaries = summarize_tracks(table)
    carried = (
        Carried(803, 1, np.array([20.0, 10.0]), -0.1, np.empty((0, 0))),
        Carried(12, 1, np.array([30.0, 20.0]), -0.1, np.empty((0, 0))),
    )
    cfg = RosterConfig(60.0, 2, carried=carried)
    out = assign_roster(_each_alone(table), summaries, table, None, cfg)
    player = out.result.player_track
    assert player[1] == player[4] == 803
    assert player[2] == player[3] == 12


def test_a_player_coming_back_on_keeps_the_id_given() -> None:
    table = _table(
        _track(1, 0, 60, (10, 10), (12, 10)),
        _track(2, 0, 28, (30, 15), (25, 1)),  # off at 30
        _track(3, 33, 60, (26, 1), (35, 12)),  # back on: played earlier as 254
    )
    summaries = summarize_tracks(table)
    subs = (Substitution(1, 30.0, incoming=254),)
    out = assign_roster(
        _each_alone(table), summaries, table, None, RosterConfig(60.0, 2, subs=subs)
    )
    assert out.result.player_track[3] == 254
    assert out.result.player_track[2] != 254


def _looks(table: TrackTable, looks: dict[int, int], seed: int = 0) -> RowSamples:
    """Crops of every row; track t looks like feature `looks[t]`."""
    rng = np.random.default_rng(seed)
    rows = np.arange(len(table))
    tids = table["track_id"].astype(int)
    desc = rng.random((len(rows), N_DIMS)) * 0.3
    desc[rows, [looks[int(t)] for t in tids]] += 2.0
    desc /= desc.sum(axis=1, keepdims=True)
    return RowSamples(rows, desc, np.ones(len(rows)))


def _gallery(feature: int, n: int = 40, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    desc = rng.random((n, N_DIMS)) * 0.3
    desc[:, feature] += 2.0
    return desc / desc.sum(axis=1, keepdims=True)


def test_carried_players_stay_apart_where_their_runs_cross() -> None:
    # A and B meet and turn back at 30s: by position and run, each next piece looks like
    # the other player's.
    table = _table(
        _track(1, 0, 29, (10, 10), (20, 10)),  # A
        _track(2, 0, 29, (30, 10), (21, 10)),  # B
        _track(3, 31, 60, (21, 10), (10, 12)),  # A turned back, from where B was
        _track(4, 31, 60, (20, 10), (30, 12)),  # B turned back, from where A was
    )
    samples = _looks(table, {1: 3, 2: 30, 3: 3, 4: 30})
    carried = (
        Carried(803, 1, np.array([10.0, 10.0]), -0.1, _gallery(3)),
        Carried(12, 1, np.array([30.0, 10.0]), -0.1, _gallery(30)),
    )
    # appearance barely counts on links: the gallery has to tell them apart
    cfg = RosterConfig(60.0, 2, carried=carried, min_gallery_s=20.0, appearance_weight=0.05)
    out = assign_roster(_each_alone(table), summarize_tracks(table), table, samples, cfg)
    player = out.result.player_track
    assert player[1] == player[3] == 803
    assert player[2] == player[4] == 12


def test_someone_new_is_not_merged_into_a_known_player() -> None:
    # A goes off at 30s; a newcomer (looks like nobody before) comes on at the same spot.
    table = _table(
        _track(1, 0, 60, (40, 10), (42, 10)),  # B, all along
        _track(2, 0, 29, (10, 10), (20, 1)),  # A, off
        _track(3, 31, 60, (20, 1), (15, 10)),  # newcomer
    )
    samples = _looks(table, {1: 30, 2: 3, 3: 50})
    carried = (
        Carried(803, 1, np.array([10.0, 10.0]), -0.1, _gallery(3)),
        Carried(12, 1, np.array([40.0, 10.0]), -0.1, _gallery(30)),
    )
    subs = (Substitution(1, 30.0),)
    cfg = RosterConfig(
        60.0, 2, subs=subs, carried=carried, min_gallery_s=20.0, appearance_weight=0.05
    )
    out = assign_roster(_each_alone(table), summarize_tracks(table), table, samples, cfg)
    player = out.result.player_track
    assert player[2] == 803
    assert player[3] not in (803, 12)


KICK_OFF = _End(-np.inf, 0.0, 2.0, False)
FULL_TIME = _End(np.inf, 30.0, 2.0, False)


def _node(track: int, t0: float, t1: float, known: int | None) -> _Node:
    here = np.array([10.0, 10.0])
    return _Node(track, t0, t1, here, here, None, known)


def test_repair_swaps_back_a_stretch_reached_through_unlabelled_pieces() -> None:
    # Each path drifted onto the other player through a piece with no label (x, y): the
    # cover only compares neighbours, so it could not see it.
    a1, x, a2 = _node(1, 0, 10, 803), _node(2, 11, 15, None), _node(3, 16, 30, 803)
    b1, y, b2 = _node(4, 0, 10, 12), _node(5, 11, 15, None), _node(6, 16, 30, 12)
    anchor_a, anchor_b = _node(-803, -1, 0, 803), _node(-12, -1, 0, 12)
    paths = [
        _Path([a1, x, b2], KICK_OFF, FULL_TIME, anchor_a),
        _Path([b1, y, a2], KICK_OFF, FULL_TIME, anchor_b),
    ]
    fixed = _repair(paths, RosterConfig(60.0, 2))
    labelled = [[n.track for n in p.nodes if n.known is not None] for p in fixed]
    assert labelled == [[1, 3], [4, 6]]  # x and y look alike: either may go either way


def test_repair_moves_who_went_off_with_the_tail() -> None:
    # Two carried players; one goes off at a substitution around 20s. The cover sent the
    # wrong one off: b's path ran on through an unlabelled piece (y) into a's pieces,
    # and a's path stopped early. Swapping the tails also swaps who went off.
    sub_end = _End(35.0, 20.0, 15.0, True)
    a1, a2, a3 = _node(1, 0, 8, 803), _node(2, 27, 40, 803), _node(3, 41, 60, 803)
    b1 = _node(4, 0, 18, None)
    anchor_a, anchor_b = _node(-803, -1, 0, 803), _node(-12, -1, 0, 12)
    end = _End(np.inf, 60.0, 2.0, False)
    paths = [
        _Path([a1], KICK_OFF, sub_end, anchor_a),
        _Path([b1, a2, a3], KICK_OFF, end, anchor_b),
    ]
    fixed = _repair(paths, RosterConfig(60.0, 2))
    assert [n.track for n in fixed[0].nodes] == [1, 2, 3] and not fixed[0].went_off
    assert [n.track for n in fixed[1].nodes] == [4] and fixed[1].went_off


def test_repair_can_change_the_first_piece_of_a_substitute() -> None:
    # A returning player (13) came on at ~320s, but their path began on a piece of a
    # carried player (803) whose own path had gone off; the substitute's own pieces sit
    # on a third path. The first pieces move too, as long as they fit the source.
    come_on = _End(305.0, 320.0, 15.0, True, 13)
    go_off = _End(335.0, 320.0, 15.0, True)
    end = _End(np.inf, 400.0, 2.0, False)
    anchor_a, anchor_c = _node(-803, -1, 0, 803), _node(-742, -1, 0, 742)
    a1, a2 = _node(1, 0, 300, 803), _node(2, 330, 400, 803)
    c1, c2 = _node(3, 0, 290, 742), _node(4, 318, 400, 13)
    paths = [
        _Path([a1], KICK_OFF, go_off, anchor_a),
        _Path([c1, c2], KICK_OFF, end, anchor_c),
        _Path([a2], come_on, end, None),
    ]
    fixed = _repair(paths, RosterConfig(400.0, 2))
    by_label = {p.label: [n.track for n in p.nodes] for p in fixed}
    assert by_label == {803: [1, 2], 742: [3], 13: [4]}
