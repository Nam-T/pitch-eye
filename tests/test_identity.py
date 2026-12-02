import numpy as np

from pitch_eye.tracking.appearance import RowSamples
from pitch_eye.tracking.identity import Identification, IdentityConfig, refine_with_gallery
from pitch_eye.tracking.stitch import StitchResult
from pitch_eye.tracking.table import TrackTable, summarize_tracks

FPS = 10.0
N_DIMS = 256
YELLOW = (-15.0, 55.0)  # Lab (a, b) of the bib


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
        "torso_a": np.full(len(t), YELLOW[0]),
        "torso_b": np.full(len(t), YELLOW[1]),
    }


def _table(*tracks: dict[str, np.ndarray]) -> TrackTable:
    return TrackTable({k: np.concatenate([t[k] for t in tracks]) for k in tracks[0]})


LOOKS = {  # three teammates in the same bib: shirt / shorts / socks colours differ
    "a": (3, 40, 90),
    "b": (10, 60, 120),
    "c": (20, 80, 200),
}


def _crops(
    look: str | tuple[str, str], n: int, rng: np.random.Generator, noise: float = 0.4
) -> np.ndarray:
    """Noisy colour histograms of one person (or of two people in one box)."""
    names = (look,) if isinstance(look, str) else look
    out = rng.random((n, N_DIMS)) * noise
    for name in names:
        out[:, list(LOOKS[name])] += 2.0 / len(names)
    return out / out.sum(axis=1, keepdims=True)


def _scene(a_until: float) -> TrackTable:
    return _table(
        _track(1, 0, a_until, (10, 10), (20, 10)),  # player a
        _track(2, 0, 60, (30, 20), (32, 20)),  # b, on the pitch all along
        _track(3, 0, 60, (40, 5), (41, 5)),  # c, too
        _track(4, 50, 55, (21, 10), (22, 10)),  # fragment after a was lost
    )


def _refine(
    fragment_look: str | tuple[str, str],
    a_until: float = 40.0,
    *,
    fragment_noise: float = 0.4,
    cfg: IdentityConfig | None = None,
) -> tuple[StitchResult, list[Identification]]:
    rng = np.random.default_rng(0)
    table = _scene(a_until)
    ids = table["track_id"].astype(int)
    desc = np.empty((len(table), N_DIMS))
    for tid, look in ((1, "a"), (2, "b"), (3, "c"), (4, fragment_look)):
        rows = ids == tid
        noise = fragment_noise if tid == 4 else 0.4
        desc[rows] = _crops(look, int(rows.sum()), rng, noise)
    samples = RowSamples(np.arange(len(table)), desc, np.ones(len(table)))
    summaries = summarize_tracks(table)
    result = StitchResult(
        player_track={1: 1, 2: 2, 3: 3, 4: 4},
        team={1: 1, 2: 1, 3: 1, 4: 1},
        junk=[],
        sideline=[],
        links=[],
    )
    return refine_with_gallery(result, summaries, table, samples, cfg)


def test_reappearing_player_is_recognised_from_the_gallery() -> None:
    refined, found = _refine("a")
    assert refined.player_track[4] == 1
    assert [(f.kind, f.to_player) for f in found] == [("rejoined", 1)]


def test_lookalike_on_the_pitch_at_the_same_time_is_another_person() -> None:
    refined, found = _refine("a", a_until=55.0)
    assert refined.player_track[4] == 4
    assert found == []


def test_box_around_two_players_is_not_given_either_id() -> None:
    refined, found = _refine(("a", "b"))
    assert refined.player_track[4] == 4
    assert found == []


def test_looking_back_detaches_a_piece_that_is_someone_else() -> None:
    rng = np.random.default_rng(1)
    table = _table(
        _track(1, 0, 40, (10, 10), (20, 10)),
        _track(5, 40.2, 48, (20, 10), (21, 10)),  # joined to a, but looks like b
        _track(2, 0, 60, (30, 20), (32, 20)),
        _track(3, 0, 60, (40, 5), (41, 5)),
    )
    ids = table["track_id"].astype(int)
    desc = np.empty((len(table), N_DIMS))
    for tid, look in ((1, "a"), (5, "b"), (2, "b"), (3, "c")):
        rows = ids == tid
        desc[rows] = _crops(look, int(rows.sum()), rng)
    result = StitchResult(
        player_track={1: 1, 5: 1, 2: 2, 3: 3},
        team={1: 1, 2: 1, 3: 1},
        junk=[],
        sideline=[],
        links=[],
    )
    refined, found = refine_with_gallery(
        result,
        summarize_tracks(table),
        table,
        RowSamples(np.arange(len(table)), desc, np.ones(len(table))),
    )
    assert refined.player_track[5] == 5  # its own id again: b was on the pitch then
    assert [(f.kind, f.track_ids, f.to_player) for f in found] == [("detached", [5], 2)]
    assert refined.player_track[1] == 1


def test_no_substitute_yet_means_a_blurry_fragment_is_the_missing_player() -> None:
    """Too blurred to be sure on looks alone; but before any substitution it must be a."""
    roster = IdentityConfig(no_new_players_before_s=60)
    _, alone = _refine("a", fragment_noise=3.0)
    assert alone == []
    refined, found = _refine("a", fragment_noise=3.0, cfg=roster)
    assert refined.player_track[4] == 1
    assert [(f.kind, f.to_player) for f in found] == [("roster", 1)]
    late = IdentityConfig(no_new_players_before_s=45)  # fragment at 50s: a substitute?
    assert _refine("a", fragment_noise=3.0, cfg=late)[1] == []


def test_no_substitute_yet_never_forces_someone_who_looks_like_another_player() -> None:
    """Only a could be there, but the fragment looks like c (on the pitch): not forced."""
    roster = IdentityConfig(no_new_players_before_s=60)
    for noise in (1.5, 3.0):
        refined, found = _refine("c", fragment_noise=noise, cfg=roster)
        assert refined.player_track[4] == 4
        assert found == []
