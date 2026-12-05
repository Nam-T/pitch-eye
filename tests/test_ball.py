import numpy as np

from pitch_eye.detection.ball import BallCandidates
from pitch_eye.detection.cache import DetectionCache
from pitch_eye.detection.pose import N_KEYPOINTS, Poses
from pitch_eye.tracking.ball import (
    BallConfig,
    at_a_foot,
    choose_path,
    on_a_body,
    static_candidates,
)

FPS = 30.0


def _cands(rows: list[tuple[int, float, float, float]]) -> tuple[BallCandidates, np.ndarray]:
    """(frame, x_m, y_m, confidence) -> candidates (pixels = metres x 10) and their xy."""
    arr = np.array(rows, dtype=float)
    frames = arr[:, 0].astype(np.int64)
    xy = arr[:, 1:3]
    px = xy * 10
    boxes = np.column_stack([px - 5, px + 5])
    index = np.arange(frames.min(), frames.max() + 1)
    cands = BallCandidates("v", FPS, index, index / FPS, frames, boxes, arr[:, 3])
    return cands, xy


def test_the_path_follows_the_ball_not_the_brighter_noise() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for f in range(90):  # the ball rolls 3m/s along y = 10; every 10th frame it is missed
        if f % 10 != 5:
            rows.append((f, 10 + 0.1 * f, 10.0, 0.3))
        for _ in range(2):  # shoes, heads: anywhere, sometimes more confident than the ball
            rows.append((f, rng.uniform(0, 50), rng.uniform(0, 30), rng.uniform(0.05, 0.4)))
    cands, xy = _cands(rows)
    path = choose_path(cands, xy, np.ones(len(cands), dtype=bool), BallConfig())
    on_ball = np.abs(xy[path, 1] - 10.0) < 1e-9
    assert on_ball.mean() > 0.95
    assert on_ball.sum() == 81  # every frame where the ball was seen
    assert (np.diff(cands.frame[path]) > 0).all()  # one candidate per frame


def test_something_lying_still_for_long_is_not_the_ball() -> None:
    rows = [(f, 24.0, 2.5, 0.2) for f in range(0, 900)]  # a spare ball at the line, 30s
    rows += [(f, 10 + 0.1 * f, 15.0, 0.3) for f in range(0, 60)]
    cands, xy = _cands(rows)
    still = static_candidates(cands, xy, BallConfig())
    assert still[:900].all() and not still[900:].any()


def test_a_candidate_on_a_shirt_is_not_the_ball() -> None:
    cands, _ = _cands([(0, 10.0, 10.0, 0.4), (0, 10.0, 11.6, 0.4)])  # centres (100, 100/116)
    people = DetectionCache(
        "v",
        FPS,
        np.array([0]),
        np.array([0.0]),
        np.array([0]),
        np.array([[90.0, 60.0, 110.0, 120.0]]),  # a player standing 60px tall
        np.array([0.9]),
        np.zeros((1, 3)),
    )
    # 100 is in the box's top 70% (60-102): a shirt; 116 is near the feet: a ball
    assert on_a_body(cands, people, 0.7).tolist() == [True, False]


def test_a_candidate_at_an_ankle_is_the_ball_even_inside_the_box() -> None:
    # a player near the camera, 100px tall, dribbling: the ball high up in their box
    cands, _ = _cands([(0, 10.0, 15.0, 0.5), (0, 10.0, 12.0, 0.5)])  # centres (100, 150/120)
    kp = np.zeros((1, N_KEYPOINTS, 2))
    kp[0, 15], kp[0, 16] = (95.0, 160.0), (110.0, 175.0)  # ankles: one lifted to the ball
    kp[0, 9], kp[0, 10] = (100.0, 118.0), (60.0, 118.0)  # a wrist by the second candidate
    kp[0, 11], kp[0, 12] = (95.0, 115.0), (105.0, 115.0)
    poses = Poses(
        "v",
        FPS,
        np.array([0]),
        np.array([7]),
        np.array([[80.0, 80.0, 120.0, 180.0]]),
        kp,
        np.ones((1, N_KEYPOINTS)),
    )
    # 150 is 0.11 body heights from an ankle; 120 is nearer a wrist than an ankle
    assert at_a_foot(cands, poses, BallConfig()).tolist() == [True, False]
