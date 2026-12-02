"""Multi-object tracking: assign stable IDs across frames."""

from pitch_eye.tracking.pipeline import FrameTracks, TracksCsvWriter, track_video
from pitch_eye.tracking.tracker import PlayerTracker, TrackerConfig

__all__ = ["FrameTracks", "PlayerTracker", "TrackerConfig", "TracksCsvWriter", "track_video"]
