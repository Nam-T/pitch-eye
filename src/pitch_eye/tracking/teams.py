"""Split tracks into two teams by bib color (unsupervised: works for any 2 bib colors)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.cluster.vq import kmeans2

from pitch_eye.detection.detections import FloatArray
from pitch_eye.tracking.table import TrackSummary

NO_TEAM = -1  # no bib (goalkeepers, referee, ...) or too little color evidence
# Looks like a bib, but too few clear frames to tell which: decided later by the chain
# the track is stitched into (see split.confirm_teams and stitch.py).
UNSURE_TEAM = -3
BIB_TEAMS = (0, 1)


@dataclass(frozen=True, slots=True)
class TeamModel:
    centers_ab: FloatArray  # (2, 2) Lab (a, b) per team, ordered by hue
    names: tuple[str, str]
    colors_bgr: tuple[tuple[int, int, int], tuple[int, int, int]]
    max_distance: float  # farther from both bib colors: another kit (e.g. a goalkeeper)

    def nearest(self, ab: FloatArray) -> int:
        """Closest bib color, however far (one frame's color drifts with the lighting)."""
        return int(np.argmin(np.linalg.norm(self.centers_ab - ab, axis=1)))

    def assign(self, ab: FloatArray) -> int:
        if np.isnan(ab).any():
            return NO_TEAM
        dist = np.linalg.norm(self.centers_ab - ab, axis=1)
        best = int(np.argmin(dist))
        return best if dist[best] <= self.max_distance else NO_TEAM


def _lab_ab_to_bgr(ab: FloatArray) -> tuple[int, int, int]:
    """Vivid display color with the hue of the bib (full saturation and brightness)."""
    lab = np.array([[[170, ab[0] + 128, ab[1] + 128]]]).clip(0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)
    hsv[0, 0, 1:] = 255
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def _color_name(bgr: tuple[int, int, int]) -> str:
    hsv = cv2.cvtColor(np.array([[bgr]], dtype=np.uint8), cv2.COLOR_BGR2HSV)[0, 0]
    hue, sat = int(hsv[0]), int(hsv[1])  # OpenCV hue: 0-179
    if sat < 40:
        return "gray"
    for limit, name in (
        (8, "red"),
        (20, "orange"),
        (35, "yellow"),
        (85, "green"),
        (100, "cyan"),
        (130, "blue"),
        (160, "purple"),
    ):
        if hue < limit:
            return name
    return "red"


def fit_team_model(
    samples_ab: FloatArray, *, max_distance_ratio: float = 0.6, seed: int = 0
) -> TeamModel:
    """Two bib colors from Lab (a, b) samples of people wearing a bib (k-means, k=2).

    "Far" from a bib color is relative to how far apart the two bib colors are
    (`max_distance_ratio` x their distance); far samples (another kit, e.g. a keeper in
    blue) are dropped and the colors refitted so they do not pull the bib colors.
    """
    fit = np.asarray(samples_ab, dtype=np.float64)
    if len(fit) < 2:
        raise ValueError(f"Need at least 2 bib color samples to find teams, got {len(fit)}")
    centers, _ = kmeans2(fit, 2, minit="++", seed=seed)
    max_distance = max_distance_ratio * float(np.linalg.norm(centers[0] - centers[1]))
    near = np.linalg.norm(fit[:, None, :] - centers[None], axis=2).min(axis=1) <= max_distance
    if near.sum() >= 2 and not near.all():
        centers, _ = kmeans2(fit[near], centers, minit="matrix")
        max_distance = max_distance_ratio * float(np.linalg.norm(centers[0] - centers[1]))
    order = np.argsort(np.arctan2(centers[:, 1], centers[:, 0]))  # stable order by hue
    centers = centers[order]
    colors = (_lab_ab_to_bgr(centers[0]), _lab_ab_to_bgr(centers[1]))
    return TeamModel(
        centers_ab=centers,
        names=(_color_name(colors[0]), _color_name(colors[1])),
        colors_bgr=colors,
        max_distance=max_distance,
    )


def classify_teams(
    summaries: dict[int, TrackSummary],
    *,
    min_colored_fraction: float = 0.5,
    min_fit_duration_s: float = 1.0,
    max_distance_ratio: float = 0.6,
    seed: int = 0,
) -> tuple[dict[int, int], TeamModel]:
    """Return track_id -> team (0, 1 or NO_TEAM) and the fitted team colors.

    Team colors are learned with k-means (k=2) on the median torso color of tracks that
    clearly wear a bib and last long enough; every bib-wearing track is then assigned to
    the nearest team color, unless it is far from both: a saturated kit that is not a bib
    (a goalkeeper in blue) must not be forced into a team. "Far" is relative to how far
    apart the two bib colors are (`max_distance_ratio` x their distance).
    """
    wearing_bib = {
        tid: s
        for tid, s in summaries.items()
        if s.colored_fraction >= min_colored_fraction and not np.isnan(s.torso_ab).any()
    }
    fit = np.array([s.torso_ab for s in wearing_bib.values() if s.duration_s >= min_fit_duration_s])
    if len(fit) < 2:
        raise ValueError(
            f"Need at least 2 bib-wearing tracks of >= {min_fit_duration_s}s to find teams, "
            f"got {len(fit)}"
        )
    model = fit_team_model(fit, max_distance_ratio=max_distance_ratio, seed=seed)
    teams = {
        tid: model.assign(s.torso_ab) if tid in wearing_bib else NO_TEAM
        for tid, s in summaries.items()
    }
    return teams, model


def joined_team(a: int, b: int) -> int | None:
    """Team of two chains joined together, or None if they cannot be one person.

    An unsure track (a bib, but which one is unclear) may join either bib team and takes
    its team: the decision is made backwards, from the evidence before and after it.
    """
    if a == b:
        return a
    if a == UNSURE_TEAM and b in BIB_TEAMS:
        return b
    if b == UNSURE_TEAM and a in BIB_TEAMS:
        return a
    return None
