"""Video ingestion: read metadata, iterate and extract frames."""

from pitch_eye.ingest.video import (
    Frame,
    VideoInfo,
    VideoOpenError,
    extract_frames,
    iter_frames,
    probe,
)

__all__ = ["Frame", "VideoInfo", "VideoOpenError", "extract_frames", "iter_frames", "probe"]
