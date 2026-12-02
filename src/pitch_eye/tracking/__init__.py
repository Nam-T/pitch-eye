"""Multi-object tracking: assign stable IDs across frames."""

from pitch_eye.tracking.pipeline import (
    TrackedFrame,
    TracksCsvWriter,
    detect_video,
    team_model_from_detections,
    track_detections,
)
from pitch_eye.tracking.tracker import KitConfig, PlayerTracker, TrackerConfig

__all__ = [
    "KitConfig",
    "PlayerTracker",
    "TrackedFrame",
    "TrackerConfig",
    "TracksCsvWriter",
    "detect_video",
    "team_model_from_detections",
    "track_detections",
]
