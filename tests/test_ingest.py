from pathlib import Path

import cv2
import numpy as np
import pytest

from pitch_eye.ingest import VideoOpenError, extract_frames, iter_frames, probe

FPS = 10
N_FRAMES = 30
SIZE = (64, 48)  # width, height


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, SIZE)
    assert writer.isOpened()
    for i in range(N_FRAMES):
        writer.write(np.full((SIZE[1], SIZE[0], 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


def test_probe(video: Path) -> None:
    info = probe(video)
    assert (info.width, info.height) == SIZE
    assert info.fps == pytest.approx(FPS)
    assert info.frame_count == N_FRAMES
    assert info.duration_s == pytest.approx(3.0)


def test_iter_frames_stride_and_range(video: Path) -> None:
    frames = list(iter_frames(video, stride=5, start_s=1.0, end_s=2.5))
    assert [f.index for f in frames] == [10, 15, 20]
    assert frames[0].timestamp_s == pytest.approx(1.0)


def test_iter_frames_rejects_bad_args(video: Path) -> None:
    with pytest.raises(ValueError):
        list(iter_frames(video, stride=0))
    with pytest.raises(ValueError):
        list(iter_frames(video, start_s=2.0, end_s=1.0))


def test_extract_frames(video: Path, tmp_path: Path) -> None:
    out = tmp_path / "frames"
    paths = extract_frames(video, out, every_s=1.0)
    assert len(paths) == 3
    assert all(p.is_file() for p in paths)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoOpenError):
        probe(tmp_path / "nope.mp4")
