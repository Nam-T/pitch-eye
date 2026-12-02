from pathlib import Path

import numpy as np
import pytest

from pitch_eye.tracking.appearance import (
    BODY_PARTS,
    describe,
    distance,
    isolated,
    pool,
    sharpness,
)

GRASS = (40, 140, 40)  # BGR


def _player(
    sleeves: tuple[int, int, int], shorts: tuple[int, int, int], seed: int = 0
) -> np.ndarray:
    """Grass frame with one 40x120 player: orange bib, given sleeves / shorts colors.

    Sensor noise is added: flat synthetic colors are not what CLAHE sees in real video.
    """
    img = np.full((200, 200, 3), GRASS, np.uint8)
    x1, y1, w, h = 80, 40, 40, 120
    img[y1 + 18 : y1 + 54, x1 : x1 + w] = sleeves
    img[y1 + 18 : y1 + 54, x1 + 12 : x1 + 28] = (0, 120, 255)  # bib over the torso center
    img[y1 + 58 : y1 + 82, x1 + 6 : x1 + 34] = shorts
    img[y1 + 82 : y1 + 106, x1 + 4 : x1 + 36] = (230, 230, 230)  # socks
    img[y1 + 106 : y1 + h, x1 : x1 + w] = (20, 20, 20)  # shoes
    noise = np.random.default_rng(seed).normal(0, 6, img.shape)
    return np.asarray(np.clip(img + noise, 0, 255), dtype=np.uint8)


BOX = np.array([80.0, 40.0, 120.0, 160.0])


def test_same_player_is_closer_than_teammate_with_other_inner_shirt() -> None:
    a = describe(_player((240, 240, 240), (30, 30, 30)), BOX)
    a_again = describe(_player((235, 238, 236), (34, 30, 28), seed=1), BOX)
    teammate = describe(_player((90, 40, 20), (30, 30, 30), seed=2), BOX)  # navy sleeves, same bib
    assert a is not None and a_again is not None and teammate is not None
    assert len(a) == len(BODY_PARTS) * 64
    assert distance(a, a_again) < 0.25  # real same-player pairs: median ~0.2
    assert distance(a, teammate) > distance(a, a_again) + 0.1


def test_distance_bounds() -> None:
    a = describe(_player((240, 240, 240), (30, 30, 30)), BOX)
    assert a is not None
    assert distance(a, a) == pytest.approx(0.0, abs=1e-6)
    assert 0.0 <= distance(a, a[::-1].copy()) <= 1.0


def test_unusable_boxes() -> None:
    img = _player((240, 240, 240), (30, 30, 30))
    assert describe(img, np.array([80.0, 40.0, 85.0, 160.0])) is None  # too narrow
    assert describe(np.full((200, 200, 3), GRASS, np.uint8), BOX) is None  # only grass


def test_pool_keeps_sharpest() -> None:
    d = [np.full(4, 1.0), np.full(4, 2.0), np.full(4, 100.0)]
    pooled = pool(d, [10.0, 9.0, 0.1], keep=0.67)
    np.testing.assert_allclose(pooled, np.full(4, 1.5))
    with pytest.raises(ValueError):
        pool(d, [1.0])


def test_sharpness_drops_with_blur() -> None:
    import cv2

    img = _player((240, 240, 240), (30, 30, 30))
    blurred = np.asarray(cv2.GaussianBlur(img, (15, 15), 5), dtype=np.uint8)
    assert sharpness(blurred, BOX) < sharpness(img, BOX)


def test_isolated() -> None:
    boxes = np.array([[0, 0, 10, 40], [9, 0, 19, 40], [100, 0, 110, 40]], float)
    assert isolated(boxes).tolist() == [False, False, True]


def test_track_appearance_from_video(tmp_path: Path) -> None:
    import cv2

    from pitch_eye.tracking.appearance import AppearanceConfig, sample_rows, track_appearance
    from pitch_eye.tracking.table import TrackTable

    video = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (200, 200))
    for i in range(12):
        writer.write(_player((240, 240, 240), (30, 30, 30), seed=i))
    writer.release()
    n = 12
    rows = {
        "frame": np.arange(n, dtype=float),
        "track_id": np.ones(n),
        "confidence": np.full(n, 0.9),
        "x1": np.full(n, 80.0),
        "y1": np.full(n, 40.0),
        "x2": np.full(n, 120.0),
        "y2": np.full(n, 160.0),
    }
    cfg = AppearanceConfig(frame_step=1, min_box_height_px=30)
    table = TrackTable(rows)
    looks = track_appearance(table, sample_rows(video, table, cfg), cfg)
    assert set(looks) == {1}
    same = describe(_player((240, 240, 240), (30, 30, 30), seed=99), BOX)
    other = describe(_player((90, 40, 20), (30, 30, 30), seed=98), BOX)
    assert same is not None and other is not None
    assert distance(looks[1], same) < distance(looks[1], other)

    # A second box overlapping every crop: no clear crop left, appearance unknown.
    crowded = TrackTable({k: np.concatenate([v, v]) for k, v in rows.items()})
    crowded.columns["track_id"][n:] = 2
    assert track_appearance(crowded, sample_rows(video, crowded, cfg), cfg) == {}
