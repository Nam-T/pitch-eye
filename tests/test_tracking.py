from pathlib import Path

import numpy as np
import pytest

from pitch_eye.calibration import PitchTemplate
from pitch_eye.detection import PERSON_CLASS, Detections, points_in_mask
from pitch_eye.tracking import PlayerTracker
from pitch_eye.viz.annotate import Marks, compose_frame, draw_radar, marks_from_tracks, track_color


def _dets(boxes: list[list[float]], conf: float = 0.9) -> Detections:
    n = len(boxes)
    return Detections.create(np.array(boxes, dtype=float), np.full(n, conf), np.zeros(n, dtype=int))


def test_detections_foot_points_and_mask_filter() -> None:
    dets = _dets([[10, 10, 30, 50], [100, 100, 120, 190]])
    np.testing.assert_allclose(dets.foot_points, [[20, 50], [110, 190]])
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[40:60, 0:50] = 255
    keep = points_in_mask(dets.foot_points, mask)
    assert keep.tolist() == [True, False]
    assert len(dets[keep]) == 1


def test_points_outside_image_are_not_in_mask() -> None:
    mask = np.full((10, 10), 255, dtype=np.uint8)
    pts = np.array([[-1.0, 5.0], [5.0, 12.0], [5.0, 5.0]])
    assert points_in_mask(pts, mask).tolist() == [False, False, True]


def test_detections_validates_shapes() -> None:
    with pytest.raises(ValueError):
        Detections(
            np.zeros((2, 4)), np.zeros(3), np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
        )


def test_tracker_keeps_ids_for_moving_players() -> None:
    tracker = PlayerTracker(fps=30)
    seen: list[list[int]] = []
    for t in range(20):
        dets = _dets([[100 + 3 * t, 100, 140 + 3 * t, 200], [500 - 2 * t, 300, 540 - 2 * t, 400]])
        tracks = tracker.update(dets)
        seen.append(sorted(int(i) for i in tracks.track_id))
    stable = seen[5:]
    assert all(len(ids) == 2 for ids in stable)
    assert all(ids == stable[0] for ids in stable)
    assert (tracks.class_id == PERSON_CLASS).all()


def test_tracker_handles_empty_frames() -> None:
    tracker = PlayerTracker(fps=30)
    assert len(tracker.update(Detections.empty())) == 0


def test_tracker_rejects_bad_fps() -> None:
    with pytest.raises(ValueError):
        PlayerTracker(fps=0)


def test_viz_shapes() -> None:
    tpl = PitchTemplate(50, 30, 3.6)
    marks = Marks(
        np.zeros((2, 4)),
        np.array([[10.0, 5.0], [np.nan, 1.0]]),
        ["1", "2"],
        [(0, 0, 255), (255, 0, 0)],
    )
    radar = draw_radar(tpl, marks, px_per_m=10)
    assert radar.shape == (340, 540, 3)
    image = np.zeros((2160, 3840, 3), dtype=np.uint8)
    dets = Detections.create(
        np.array([[100.0, 100, 200, 300]]), np.array([0.9]), np.array([0]), np.array([7])
    )
    out = compose_frame(image, tpl, marks_from_tracks(dets, np.array([[25.0, 15.0]])))
    assert out.shape == (1080, 1920, 3)
    assert track_color(7) == track_color(7) and track_color(7) != track_color(8)


def test_detector_requires_existing_weights(tmp_path: Path) -> None:
    from pitch_eye.detection.detector import PlayerDetector

    with pytest.raises(FileNotFoundError):
        PlayerDetector(tmp_path / "missing.pt")


def test_marks_validates_lengths() -> None:
    with pytest.raises(ValueError):
        Marks(np.zeros((2, 4)), np.zeros((2, 2)), ["a"], [(0, 0, 0), (0, 0, 0)])
