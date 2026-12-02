"""Multi-object tracking with ByteTrack (Ultralytics implementation, used standalone).

Used standalone (not via `model.track`) so detections can be filtered first, e.g. to drop
people standing on adjacent pitches before they get track IDs.

Team-aware: ByteTrack matches boxes by overlap only, so when a yellow and a red player
cross, a track can jump from one to the other (seen several times on a real match, often
while the track was briefly lost). Given the bib colors, every detection gets a kit label
(team 0, team 1, no bib, or unknown), every track remembers the kit it has been seen in,
and a track with a clearly established bib color is never matched to a detection showing
the other bib color.

Boxes touching another box still carry their kit, even though the torso may be partly the
neighbour's: ignoring them let a red track walk onto a yellow player during contact on the
sample match. A track wrongly cut that way gets an unsure team in `clean` and is put back
by stitching (split.vote_teams, stitch.py).

Only bib against bib is forbidden. "No bib" is not a hard label: on the sample match the
keepers' blue and navy kits read as the red bib in about a quarter of their frames, and
forbidding those matches cut the keepers' tracks into pieces.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from pitch_eye.detection.detections import BoolArray, Detections, FloatArray, IntArray
from pitch_eye.tracking.teams import TeamModel

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

NO_BIB_KIT = 2  # clearly no bib: keeper kit, referee
UNKNOWN_KIT = 3  # not enough color to tell (shadow, turned body, partly hidden)
BIB_KITS = (0, 1)  # the two teams' bib colors, as TeamModel orders them


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    high_thresh: float = 0.25  # detections above this start / continue tracks
    low_thresh: float = 0.1  # weaker detections only continue existing tracks
    new_track_thresh: float = 0.3
    match_thresh: float = 0.8
    lost_buffer_s: float = 2.0  # keep a lost track this long before dropping its ID


@dataclass(frozen=True, slots=True)
class KitConfig:
    min_bib_saturation: float = 0.25  # colored torso share to read a bib color
    max_no_bib_saturation: float = 0.05  # below: clearly no bib
    far_ratio: float = 1.5  # x TeamModel.max_distance: a colored kit this far is not a bib
    memory: int = 90  # kit votes a track remembers (~3s at 30 fps)
    min_votes: int = 10  # a track's kit is established after this many votes ...
    min_share: float = 0.8  # ... agreeing at least this much


def detection_kits(torso: FloatArray, model: TeamModel, cfg: KitConfig | None = None) -> IntArray:
    """Kit label per detection from its torso features (sat, Lab a, Lab b)."""
    cfg = cfg or KitConfig()
    torso = np.asarray(torso, dtype=np.float64).reshape(-1, 3)
    sat = np.nan_to_num(torso[:, 0], nan=0.0)
    ab = torso[:, 1:]
    kits = np.full(len(torso), UNKNOWN_KIT, dtype=np.int64)
    colored = (sat >= cfg.min_bib_saturation) & ~np.isnan(ab).any(axis=1)
    if colored.any():
        dist = np.linalg.norm(ab[colored, None, :] - model.centers_ab[None], axis=2)
        nearest = dist.argmin(axis=1)
        far = dist.min(axis=1) > cfg.far_ratio * model.max_distance
        kits[colored] = np.where(far, NO_BIB_KIT, nearest)
    kits[sat <= cfg.max_no_bib_saturation] = NO_BIB_KIT
    return kits


class _KitMemory:
    """Recent kit votes per track id; a kit is 'established' once votes clearly agree."""

    def __init__(self, cfg: KitConfig) -> None:
        self._cfg = cfg
        self._votes: dict[int, deque[int]] = {}

    def add(self, track_id: int, kit: int) -> None:
        if kit == UNKNOWN_KIT:
            return
        self._votes.setdefault(track_id, deque(maxlen=self._cfg.memory)).append(kit)

    def established(self, track_id: int) -> int | None:
        votes = self._votes.get(track_id)
        if not votes or len(votes) < self._cfg.min_votes:
            return None
        values, counts = np.unique(np.fromiter(votes, dtype=np.int64), return_counts=True)
        best = int(np.argmax(counts))
        return int(values[best]) if counts[best] >= self._cfg.min_share * len(votes) else None


def _team_aware_tracker_class() -> type:
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils import matching

    class TeamAwareBYTETracker(BYTETracker):
        """BYTETracker whose matching forbids track/detection pairs of different kits."""

        def __init__(self, args: SimpleNamespace, kit_of: Callable[[int], int | None]) -> None:
            super().__init__(args)  # type: ignore[no-untyped-call]  # untyped upstream
            self._kit_of = kit_of

        def _forbidden(self, tracks: list[Any], detections: list[Any]) -> BoolArray:
            out = np.zeros((len(tracks), len(detections)), dtype=bool)
            for i, track in enumerate(tracks):
                kit = self._kit_of(int(track.track_id))
                if kit is None or kit not in BIB_KITS:
                    continue
                for j, det in enumerate(detections):
                    det_kit = int(det.cls)
                    out[i, j] = det_kit in BIB_KITS and det_kit != kit
            return out

        def get_dists(self, tracks: list[Any], detections: list[Any]) -> FloatArray:
            dists: FloatArray = super().get_dists(tracks, detections)
            if dists.size:
                dists[self._forbidden(tracks, detections)] = 1.0
            return dists

        def _second_association(
            self,
            strack_pool: list[Any],
            u_track: list[int],
            detections_second: list[Any],
            activated: list[Any],
            refind: list[Any],
            lost: list[Any],
        ) -> None:
            # Same as upstream (IoU only for weak detections), plus the kit constraint.
            remaining = [
                strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked
            ]
            unmatched = list(range(len(remaining)))
            if remaining and detections_second:
                dists = matching.iou_distance(remaining, detections_second)
                dists[self._forbidden(remaining, detections_second)] = 1.0
                matches, unmatched, _ = matching.linear_assignment(dists, thresh=0.5)
                self._apply_matches(matches, remaining, detections_second, activated, refind)
            for i in unmatched:
                remaining[i].mark_lost()
                lost.append(remaining[i])

    return TeamAwareBYTETracker


class _ByteTrackInput:
    """Adapter exposing what BYTETracker reads: conf, cls, xywh, xyxy, boolean indexing."""

    def __init__(self, dets: Detections, cls: IntArray) -> None:
        self.conf = dets.confidence.astype(np.float32)
        self.cls = cls.astype(np.float32)
        self.xyxy = dets.xyxy.astype(np.float32)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.column_stack([self.xyxy[:, :2] + wh / 2, wh]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: BoolArray | IntArray) -> _ByteTrackInput:
        out = object.__new__(_ByteTrackInput)
        out.conf, out.cls = self.conf[mask], self.cls[mask]
        out.xyxy, out.xywh = self.xyxy[mask], self.xywh[mask]
        return out


@dataclass(frozen=True, slots=True)
class TrackedObjects:
    tracks: Detections  # with track_id set
    det_index: IntArray  # index of each track's detection in the input of `update`


class PlayerTracker:
    """Assign stable track IDs to detections across frames.

    With a TeamModel, tracks never jump between players of different kits; pass each
    frame's torso features to `update`.
    """

    def __init__(
        self,
        fps: float,
        config: TrackerConfig | None = None,
        team_model: TeamModel | None = None,
        kit_config: KitConfig | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        cfg = config or TrackerConfig()
        self._team_model = team_model
        self._kit_cfg = kit_config or KitConfig()
        self._memory = _KitMemory(self._kit_cfg)
        args = SimpleNamespace(
            track_high_thresh=cfg.high_thresh,
            track_low_thresh=cfg.low_thresh,
            new_track_thresh=cfg.new_track_thresh,
            match_thresh=cfg.match_thresh,
            track_buffer=max(1, round(cfg.lost_buffer_s * fps)),
            fuse_score=True,
        )
        self._tracker = _team_aware_tracker_class()(args, self._kit_established)

    def _kit_established(self, track_id: int) -> int | None:
        return self._memory.established(track_id) if self._team_model is not None else None

    def update(self, dets: Detections, torso: FloatArray | None = None) -> TrackedObjects:
        """Track one frame. `torso` (N, 3) is needed for team-aware matching."""
        if self._team_model is not None and torso is not None and len(dets):
            kits = detection_kits(torso, self._team_model, self._kit_cfg)
        else:
            kits = np.full(len(dets), UNKNOWN_KIT, dtype=np.int64)
        rows: FloatArray = np.asarray(
            self._tracker.update(_ByteTrackInput(dets, kits)), dtype=np.float64
        )
        if rows.size == 0:
            return TrackedObjects(Detections.empty(), np.empty(0, dtype=np.int64))
        # rows: [x1, y1, x2, y2, track_id, score, cls, idx]
        track_ids = rows[:, 4].astype(np.int64)
        det_index = rows[:, 7].astype(np.int64)
        for tid, kit in zip(track_ids, kits[det_index], strict=True):
            self._memory.add(int(tid), int(kit))
        tracks = Detections.create(
            xyxy=rows[:, :4],
            confidence=rows[:, 5],
            class_id=dets.class_id[det_index],
            track_id=track_ids,
        )
        return TrackedObjects(tracks, det_index)
