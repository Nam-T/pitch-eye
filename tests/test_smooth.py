import numpy as np

from pitch_eye.tracking.smooth import smooth_tracks
from pitch_eye.tracking.table import TrackTable

FPS = 30.0


def _run(
    seconds: float, speed: float, y: float, noise: float, seed: int = 0
) -> tuple[TrackTable, np.ndarray]:
    """One player running along x at `speed`, positions shaken by `noise` metres."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / FPS)
    true_x = 5 + speed * t
    n = len(t)
    table = TrackTable(
        {
            "frame": np.arange(n, dtype=float),
            "time_s": t,
            "player_track": np.ones(n),
            "team": np.zeros(n),
            "filled": np.zeros(n),
            "x_m": true_x + rng.normal(0, noise, n),
            "y_m": y + rng.normal(0, noise, n),
        }
    )
    return table, true_x


def _step_speed(table: TrackTable) -> np.ndarray:
    return np.hypot(np.diff(table["x_m"]), np.diff(table["y_m"])) * FPS


def test_far_side_jitter_becomes_a_human_path() -> None:
    table, true_x = _run(10, speed=4.0, y=25, noise=0.3)
    assert np.percentile(_step_speed(table), 99) > 20  # raw: impossible speeds
    out = smooth_tracks(table)
    assert _step_speed(out).max() < 8.0
    assert np.abs(out["x_m"] - true_x).mean() < 0.15
    assert np.abs(np.nanmedian(out["speed_mps"]) - 4.0) < 0.3
    assert np.array_equal(out["x_m_raw"], table["x_m"])  # raw kept


def test_box_jumping_onto_a_neighbour_is_ignored() -> None:
    table, true_x = _run(6, speed=3.0, y=10, noise=0.03)
    x = table["x_m"].copy()
    x[90:94] += 3.0  # four frames of a box taking in a neighbour's legs
    out = smooth_tracks(table.with_columns(x_m=x))
    assert np.abs(out["x_m"][90:94] - true_x[90:94]).max() < 0.3


def test_a_real_sudden_move_is_followed() -> None:
    """Consistent new positions are the player, not noise: the path goes there."""
    table, _ = _run(6, speed=0.0, y=10, noise=0.03)
    x = table["x_m"].copy()
    x[90:] += 3.0  # the measurements all agree on a new place from 3s on
    out = smooth_tracks(table.with_columns(x_m=x))
    assert np.abs(out["x_m"][120:] - x[120:]).max() < 0.3


def test_gap_is_bridged_by_a_smooth_estimate() -> None:
    table, true_x = _run(8, speed=3.0, y=10, noise=0.03)
    filled = np.zeros(len(table))
    filled[60:150] = 1  # 3s without detection
    x = table["x_m"].copy()
    x[60:150] = np.nan
    out = smooth_tracks(table.with_columns(x_m=x, filled=filled))
    assert not np.isnan(out["x_m"]).any()
    assert np.abs(out["x_m"][60:150] - true_x[60:150]).max() < 0.5
