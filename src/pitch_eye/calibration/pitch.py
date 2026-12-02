"""Pitch template: named landmarks in pitch coordinates (meters).

Coordinate system (seen from the camera on the near sideline):
- x: along the pitch length, 0 at the LEFT goal line, `length_m` at the RIGHT goal line.
- y: across the pitch, 0 at the NEAR sideline (camera side), `width_m` at the FAR sideline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Point = tuple[float, float]
Segment = tuple[Point, Point]


@dataclass(frozen=True, slots=True)
class PitchTemplate:
    length_m: float = 50.0
    width_m: float = 30.0
    goal_width_m: float | None = None

    def __post_init__(self) -> None:
        if self.length_m <= 0 or self.width_m <= 0:
            raise ValueError("Pitch length and width must be positive")
        if self.goal_width_m is not None and not 0 < self.goal_width_m < self.width_m:
            raise ValueError("goal_width_m must be positive and smaller than the pitch width")

    def keypoints(self) -> dict[str, Point]:
        length, width = self.length_m, self.width_m
        points: dict[str, Point] = {
            "corner_near_left": (0.0, 0.0),
            "corner_far_left": (0.0, width),
            "corner_far_right": (length, width),
            "corner_near_right": (length, 0.0),
            "halfway_near": (length / 2, 0.0),
            "halfway_far": (length / 2, width),
            "center_spot": (length / 2, width / 2),
        }
        if self.goal_width_m is not None:
            near_post = (width - self.goal_width_m) / 2
            far_post = (width + self.goal_width_m) / 2
            points |= {
                "goal_left_post_near": (0.0, near_post),
                "goal_left_post_far": (0.0, far_post),
                "goal_right_post_near": (length, near_post),
                "goal_right_post_far": (length, far_post),
            }
        return points

    def lines(self) -> dict[str, Segment]:
        length, width = self.length_m, self.width_m
        return {
            "sideline_near": ((0.0, 0.0), (length, 0.0)),
            "sideline_far": ((0.0, width), (length, width)),
            "goal_line_left": ((0.0, 0.0), (0.0, width)),
            "goal_line_right": ((length, 0.0), (length, width)),
            "halfway_line": ((length / 2, 0.0), (length / 2, width)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "length_m": self.length_m,
            "width_m": self.width_m,
            "goal_width_m": self.goal_width_m,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PitchTemplate:
        goal = data.get("goal_width_m")
        return cls(
            length_m=float(data["length_m"]),
            width_m=float(data["width_m"]),
            goal_width_m=float(goal) if goal is not None else None,
        )


# The pitch this project is filmed on: 7-a-side, 50x30m, goals 3.6m wide.
# CLI flags (--length/--width/--goal-width) override it.
DEFAULT_PITCH = PitchTemplate(length_m=50.0, width_m=30.0, goal_width_m=3.6)
