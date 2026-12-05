from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pitch_eye.detection.pose import N_KEYPOINTS, PoseConfig, Poses, Skeletons, poses_near_ball
from pitch_eye.ingest.video import BGRImage, Frame
from pitch_eye.tracking.table import TrackTable


class _OneSkeletonPerCrop:
    """A skeleton filling each crop, ankles at its bottom corners; records crop sizes."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, int]] = []

    def estimate(self, crops: Sequence[BGRImage]) -> list[Skeletons]:
        out = []
        for crop in crops:
            h, w = crop.shape[:2]
            self.shapes.append((h, w))
            kp = np.zeros((1, N_KEYPOINTS, 2))
            kp[0, 15], kp[0, 16] = (0.0, h - 1.0), (w - 1.0, h - 1.0)
            out.append(Skeletons(np.array([[0.0, 0.0, w, h]]), kp, np.ones((1, N_KEYPOINTS))))
        return out


def test_skeletons_of_players_near_the_ball_in_image_pixels(tmp_path: Path) -> None:
    tracks = TrackTable(
        {
            "frame": np.array([0.0, 0.0, 1.0]),
            "player_track": np.array([7.0, 9.0, 7.0]),
            "filled": np.array([0.0, 0.0, 1.0]),  # a filled row has no box of its own
            "x_m": np.array([10.0, 30.0, 10.5]),
            "y_m": np.array([10.0, 10.0, 10.0]),
            "x1": np.array([100.0, 300.0, 105.0]),
            "y1": np.array([200.0, 200.0, 200.0]),
            "x2": np.array([120.0, 320.0, 125.0]),
            "y2": np.array([260.0, 260.0, 260.0]),
        }
    )
    ball = TrackTable({"frame": np.array([0.0]), "x_m": np.array([11.0]), "y_m": np.array([10.0])})
    frames = [Frame(f, f / 30.0, np.zeros((400, 500, 3), dtype=np.uint8)) for f in (0, 1)]
    estimator = _OneSkeletonPerCrop()
    poses = poses_near_ball(frames, tracks, ball, estimator, fps=30.0, cfg=PoseConfig())
    # player 9 is 19m from the ball; frame 1 has only a filled row
    assert poses.frame.tolist() == [0] and poses.player.tolist() == [7]
    # crop: x 100-7 .. 120+7, y 200-10.5 .. 260+10.5 (pad 0.35 of 20px wide, 60px tall)
    assert estimator.shapes == [(81, 34)]
    assert poses.keypoints[0, 15].tolist() == [93.0, 189.0 + 80.0]
    assert poses.nearest(0, np.array([93.0, 269.0]), (15, 16), 0.3) == 0.0

    poses.save(tmp_path / "poses.npz")
    again = Poses.load(tmp_path / "poses.npz")
    assert again.player.tolist() == [7]
    np.testing.assert_allclose(again.keypoints, poses.keypoints)
