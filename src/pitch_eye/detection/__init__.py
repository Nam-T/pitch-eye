"""Player, ball and referee detection."""

from pitch_eye.detection.detections import (
    BALL_CLASS,
    PERSON_CLASS,
    Detections,
    points_in_mask,
)

__all__ = ["BALL_CLASS", "PERSON_CLASS", "Detections", "points_in_mask"]
