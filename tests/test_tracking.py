from pathlib import Path

import numpy as np
import pytest

from pitch_eye.calibration import PitchTemplate
from pitch_eye.detection import PERSON_CLASS, Detections, points_in_mask
from pitch_eye.detection.cache import DetectionCache, DetectionCacheBuilder
from pitch_eye.tracking import PlayerTracker
from pitch_eye.tracking.teams import TeamModel
from pitch_eye.tracking.tracker import NO_BIB_KIT, UNKNOWN_KIT, detection_kits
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
        tracks = tracker.update(dets).tracks
        seen.append(sorted(int(i) for i in tracks.track_id))
    stable = seen[5:]
    assert all(len(ids) == 2 for ids in stable)
    assert all(ids == stable[0] for ids in stable)
    assert (tracks.class_id == PERSON_CLASS).all()


def test_tracker_handles_empty_frames() -> None:
    tracker = PlayerTracker(fps=30)
    assert len(tracker.update(Detections.empty()).tracks) == 0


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


_YELLOW, _RED = (0.0, 60.0), (60.0, 30.0)
_TEAMS = TeamModel(
    centers_ab=np.array([_YELLOW, _RED]),
    names=("yellow", "red"),
    colors_bgr=((0, 255, 255), (0, 0, 255)),
    max_distance=20.0,
)


def _torso(*kits: tuple[float, float] | None) -> np.ndarray:
    """Torso features (sat, a, b): a bib color, or None for a dark no-bib shirt."""
    return np.array([[0.6, *ab] if ab else [0.0, np.nan, np.nan] for ab in kits])


def test_detection_kits_labels_bibs_no_bib_and_unknown() -> None:
    torso = np.array(
        [
            [0.6, 2.0, 58.0],  # yellow
            [0.6, 57.0, 33.0],  # red
            [0.6, -40.0, -40.0],  # colored but far from both bibs: keeper kit
            [0.01, np.nan, np.nan],  # no color at all
            [0.15, 0.0, 60.0],  # some color, not enough to read
        ]
    )
    assert detection_kits(torso, _TEAMS).tolist() == [0, 1, NO_BIB_KIT, NO_BIB_KIT, UNKNOWN_KIT]


def _handover_ids(team_model: TeamModel | None) -> tuple[set[int], set[int]]:
    """A red player is lost for a moment; a yellow player steps into the same spot.

    The jump seen on the real match: plain ByteTrack revives the lost red track on the
    yellow player, who then carries the red player's id.
    """
    tracker = PlayerTracker(fps=30, team_model=team_model)
    red_ids: set[int] = set()
    yellow_ids: set[int] = set()
    for t in range(60):
        if t < 30:
            dets, kit, ids = _dets([[200.0, 100, 240, 200]]), _RED, red_ids
        elif t < 35:
            continue  # nobody detected
        else:
            dets, kit, ids = _dets([[203.0, 101, 243, 201]]), _YELLOW, yellow_ids
        ids.update(int(i) for i in tracker.update(dets, _torso(kit)).tracks.track_id)
    return red_ids, yellow_ids


def test_plain_tracker_jumps_between_kits() -> None:
    red, yellow = _handover_ids(None)
    assert red & yellow  # documents the failure the team-aware tracker fixes


def test_team_aware_tracker_never_gives_one_id_to_both_kits() -> None:
    red, yellow = _handover_ids(_TEAMS)
    assert red and yellow and not red & yellow


def test_detection_cache_round_trip(tmp_path: Path) -> None:
    builder = DetectionCacheBuilder("match.mp4", 29.97)
    builder.add(0, 0.0, _dets([[0, 0, 10, 20], [5, 5, 15, 25]]), _torso(_YELLOW, None))
    builder.add(1, 0.033, Detections.empty(), np.empty((0, 3)))
    builder.add(2, 0.067, _dets([[1, 1, 11, 21]], conf=0.4), _torso(_RED))
    path = tmp_path / "dets.npz"
    builder.build().save(path)
    cache = DetectionCache.load(path)
    frames = list(cache.iter_frames())
    assert [f[0] for f in frames] == [0, 1, 2]
    assert [len(f[2]) for f in frames] == [2, 0, 1]
    np.testing.assert_allclose(frames[2][2].confidence, [0.4], atol=1e-6)
    np.testing.assert_allclose(frames[2][3], _torso(_RED), atol=1e-5)
    assert cache.video == "match.mp4" and cache.fps == pytest.approx(29.97)


def test_keeper_track_survives_frames_read_as_a_bib() -> None:
    """A keeper's kit sometimes reads as a bib color; that must not cut the keeper's track."""
    tracker = PlayerTracker(fps=30, team_model=_TEAMS)
    ids: set[int] = set()
    for t in range(60):
        kit = _RED if t % 4 == 0 else None
        out = tracker.update(_dets([[200.0 + t, 100, 240 + t, 200]]), _torso(kit))
        ids.update(int(i) for i in out.tracks.track_id)
    assert len(ids) == 1


def test_mask_roi_and_shift_detections() -> None:
    from pitch_eye.tracking.pipeline import _mask_roi, _shift_detections

    empty = np.zeros((200, 300), dtype=np.uint8)
    assert _mask_roi(empty, 300, 200) is None

    mask = np.zeros((1000, 2000), dtype=np.uint8)
    mask[500:800, 400:1600] = 255
    roi = _mask_roi(mask, 2000, 1000)
    assert roi == (340, 380, 1660, 820)

    dets = _dets([[10.0, 20.0, 30.0, 60.0]])
    shifted = _shift_detections(dets, 340, 380)
    np.testing.assert_allclose(shifted.xyxy, [[350.0, 400.0, 370.0, 440.0]])
    assert len(_shift_detections(Detections.empty(), 10, 20)) == 0


def test_prefetch_frames_propagates_errors() -> None:
    from pitch_eye.ingest import Frame
    from pitch_eye.tracking.pipeline import _prefetch_frames

    def failing() -> list[Frame]:  # pragma: no cover
        raise RuntimeError("boom")

    def gen() -> object:
        yield Frame(0, 0.0, np.zeros((10, 10, 3), dtype=np.uint8))
        failing()

    it = _prefetch_frames(gen(), maxsize=2)  # type: ignore[arg-type]
    assert next(it).index == 0
    with pytest.raises(RuntimeError, match="boom"):
        next(it)


def test_detect_video_batches_crops_roi_and_matches_full_frame(tmp_path: Path) -> None:
    import cv2

    from pitch_eye.calibration import Calibration, CameraModel, Observations, pitch_mask
    from pitch_eye.tracking.pipeline import _mask_roi, detect_video

    w, h = 640, 480
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (w, h))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.full((h, w, 3), 128, dtype=np.uint8))
    writer.release()

    # Map pitch (50x30m) to pixel rect [100..540] x [280..440] (top of frame is outside ROI).
    world = np.array([[0, 30], [50, 30], [0, 0], [50, 0]], dtype=np.float64)
    pixels = np.array([[100, 280], [540, 280], [100, 440], [540, 440]], dtype=np.float64)
    shell = CameraModel(w, h, np.eye(3))
    homography, _ = cv2.findHomography(world, shell.normalize(pixels), 0)
    calib = Calibration(
        CameraModel(w, h, np.asarray(homography, dtype=np.float64)),
        PitchTemplate(50, 30, 3.6),
        Observations(),
        None,
    )
    roi = _mask_roi(pitch_mask(calib.model, calib.template, margin_m=1.5), w, h)
    assert roi is not None
    rx1, ry1, _, _ = roi

    class FakeBatchDetector:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.shapes: list[tuple[int, int]] = []

        def detect(self, image: np.ndarray) -> Detections:
            return self.detect_batch([image])[0]

        def detect_batch(self, images: list[np.ndarray]) -> list[Detections]:
            self.batch_sizes.append(len(images))
            self.shapes.extend((img.shape[0], img.shape[1]) for img in images)
            return [_dets([[250.0 - rx1, 320.0 - ry1, 290.0 - rx1, 380.0 - ry1]]) for _ in images]

    # Use a single-frame fallback detector (no detect_batch) vs batch detector.
    class FakeSingleDetector:
        def detect(self, image: np.ndarray) -> Detections:
            assert image.shape == (h, w, 3)
            return _dets([[250.0, 320.0, 290.0, 380.0]])

    batch_det = FakeBatchDetector()
    c_full = detect_video(
        video, calib, FakeSingleDetector(), batch_size=2, crop_roi=False, prefetch=0
    )
    c_fast = detect_video(video, calib, batch_det, batch_size=2, crop_roi=True, prefetch=2)

    assert batch_det.batch_sizes == [2, 2, 1]
    assert all(sh[0] < h for sh in batch_det.shapes)
    assert len(c_fast) == len(c_full) == 5
    np.testing.assert_allclose(c_fast.xyxy, c_full.xyxy)
