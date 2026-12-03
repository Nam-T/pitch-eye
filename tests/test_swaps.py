import numpy as np

from pitch_eye.tracking.appearance import RowSamples
from pitch_eye.tracking.identity import fit_identity
from pitch_eye.tracking.swaps import KIT_CHANGE, cut_swaps, find_kit_jumps, find_swaps
from pitch_eye.tracking.table import TrackTable

FPS = 10.0
N_DIMS = 64
LOOK = {"a": 3, "b": 30, "c": 50}


def _track(
    tid: int, t0: float, t1: float, start: tuple[float, float], end: tuple[float, float]
) -> dict[str, np.ndarray]:
    t = np.arange(t0, t1 + 1e-9, 1 / FPS)
    frac = np.linspace(0, 1, len(t))
    return {
        "frame": np.round(t * FPS),
        "time_s": t,
        "track_id": np.full(len(t), tid, dtype=float),
        "x_m": start[0] + frac * (end[0] - start[0]),
        "y_m": start[1] + frac * (end[1] - start[1]),
    }


def _table(*tracks: dict[str, np.ndarray]) -> TrackTable:
    return TrackTable({k: np.concatenate([t[k] for t in tracks]) for k in tracks[0]})


def _scene(jump_to_b: bool) -> tuple[TrackTable, RowSamples, dict[int, int]]:
    """Track 1 follows player a to the left; at 20s it lands on teammate b (track 2,
    lost 1.5s earlier right there) and follows b from then on."""
    a_part = _track(1, 0, 19.9, (30, 15), (10.1, 15))
    b_part = _track(1, 20, 40, (8, 12), (8, 2))  # 2m from a: a lasting jump
    table = _table(
        {k: np.concatenate([a_part[k], b_part[k]]) for k in a_part},
        _track(2, 0, 18.5, (20, 5), (8, 11.8)),  # teammate b, lost near the landing point
        _track(3, 20.5, 40, (9.5, 15), (2, 15)),  # player a again, new id
        _track(4, 0, 40, (40, 25), (41, 25)),  # c, far away
    )
    rng = np.random.default_rng(1)
    who = []
    for tid, t in zip(table["track_id"].astype(int), table["time_s"], strict=True):
        if tid == 1:
            who.append("b" if (jump_to_b and t >= 20) else "a")
        else:
            who.append({2: "b", 3: "a", 4: "c"}[tid])
    rows = np.arange(len(table))
    desc = rng.random((len(rows), N_DIMS)) * 0.3
    desc[rows, [LOOK[w] for w in who]] += 2.0
    desc /= desc.sum(axis=1, keepdims=True)
    samples = RowSamples(rows, desc, np.ones(len(rows)))
    return table, samples, {1: 0, 2: 0, 3: 0, 4: 0}


def test_track_that_jumps_onto_a_teammate_is_cut_there() -> None:
    table, samples, team = _scene(jump_to_b=True)
    labels = np.array([int(d.argmax()) for d in samples.descriptors], dtype=np.int64)
    model = fit_identity(samples.descriptors, labels)
    assert model is not None
    swaps = find_swaps(table, samples, model, team)
    assert [(s.track_id, s.other_track) for s in swaps] == [(1, 2)]
    assert abs(swaps[0].time_s - 20.0) < 0.15
    cut = cut_swaps(table, swaps)
    ids, t = cut["track_id"], cut["time_s"]
    assert (ids[(t >= 20.0) & (table["track_id"] == 1)] == swaps[0].new_track_id).all()
    assert (ids[(t < 19.95) & (table["track_id"] == 1)] == 1).all()


def test_same_player_through_a_jump_is_not_cut() -> None:
    table, samples, team = _scene(jump_to_b=False)
    labels = np.array([int(d.argmax()) for d in samples.descriptors], dtype=np.int64)
    model = fit_identity(samples.descriptors, labels)
    assert model is not None
    assert find_swaps(table, samples, model, team) == []


def test_jump_without_crops_is_cut_when_both_ends_say_two_people() -> None:
    # Track 1 follows a; at 5.5s it jumps 4.5m onto teammate b (track 2, lost there at
    # 5.0s), and a new track 3 picks a up where the jump left from. No crops after it.
    table = _table(
        {
            k: np.concatenate([p[k], q[k]])
            for p, q in [
                (_track(1, 0, 5.4, (9, 18), (9, 25)), _track(1, 5.5, 7.5, (7, 29), (7, 31)))
            ]
            for k in p
        },
        _track(2, 0, 5.0, (4, 30), (6.5, 28.5)),
        _track(3, 5.7, 20, (8.7, 25), (5, 25)),
    )
    rng = np.random.default_rng(2)
    t = table["time_s"]
    clear = np.flatnonzero(~((table["track_id"] == 1) & (t >= 5.5)))
    desc = rng.random((len(clear), N_DIMS))
    desc /= desc.sum(axis=1, keepdims=True)
    samples = RowSamples(clear, desc, np.ones(len(clear)))
    labels = np.array([int(table["track_id"][r]) for r in clear], dtype=np.int64)
    model = fit_identity(samples.descriptors, labels)
    assert model is not None
    team = {1: 1, 2: 1, 3: 1}
    swaps = find_swaps(table, samples, model, team)
    assert [(s.track_id, s.other_track) for s in swaps] == [(1, 2)]
    assert abs(swaps[0].time_s - 5.5) < 0.15 and np.isnan(swaps[0].change)
    # Without the pick-up at the spot it left, the same jump is not cut.
    alone = table.filter(table["track_id"] != 3)
    keep = np.isin(samples.rows, np.flatnonzero(table["track_id"] != 3))
    rows = np.searchsorted(np.flatnonzero(table["track_id"] != 3), samples.rows[keep])
    alone_samples = RowSamples(rows, samples.descriptors[keep], np.ones(int(keep.sum())))
    assert find_swaps(alone, alone_samples, model, {1: 1, 2: 1}) == []


def _kit_track(jump_m: float, sat_before: float, sat_after: float) -> TrackTable:
    """One track: 6s at the goal line, then (at 6s) `jump_m` further on for 6s."""
    before = _track(7, 0, 5.9, (1, 10), (1.5, 10))
    after = _track(7, 6, 12, (1.5 + jump_m, 10), (2 + jump_m, 10))
    before["torso_sat"] = np.full(len(before["time_s"]), sat_before)
    after["torso_sat"] = np.full(len(after["time_s"]), sat_after)
    return _table({k: np.concatenate([before[k], after[k]]) for k in before})


def test_a_jump_from_a_keeper_to_a_bib_is_cut() -> None:
    swaps = find_kit_jumps(_kit_track(10.0, 0.05, 0.8), first_id=100)
    assert [(s.track_id, s.other_track, s.new_track_id) for s in swaps] == [(7, KIT_CHANGE, 100)]
    assert abs(swaps[0].time_s - 6.0) < 0.2


def test_no_cut_without_a_jump_or_without_a_kit_change() -> None:
    assert find_kit_jumps(_kit_track(0.0, 0.05, 0.8), first_id=100) == []  # bib out of shadow
    assert find_kit_jumps(_kit_track(10.0, 0.8, 0.8), first_id=100) == []  # same kit
