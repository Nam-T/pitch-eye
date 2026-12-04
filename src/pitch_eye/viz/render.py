"""Render an annotated video from a (cleaned) track table, without re-running detection."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from pitch_eye.calibration import PitchTemplate
from pitch_eye.ingest import iter_frames, probe
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import UNSURE_TEAM
from pitch_eye.viz.annotate import Color, Marks, compose_frame

NO_TEAM_COLOR: Color = (255, 255, 255)
UNSURE_COLOR: Color = (150, 150, 150)
BALL_COLOR: Color = (0, 255, 255)
BALL_BOX_PX = 14.0  # half size of the box drawn around the ball


def with_ball(marks: Marks, ball: TrackTable) -> Marks:
    """`marks` plus the ball (one row of `ball.csv`, or none): a yellow box labelled 'o';
    a position interpolated across a gap is a hollow dot on the radar only."""
    if len(ball) == 0:
        return marks
    x, y = float(ball["x_px"][0]), float(ball["y_px"][0])
    filled = bool(np.nan_to_num(ball["filled"][0]) > 0)
    return Marks(
        xyxy=np.vstack(
            [marks.xyxy, [[x - BALL_BOX_PX, y - BALL_BOX_PX, x + BALL_BOX_PX, y + BALL_BOX_PX]]]
        ),
        pitch_xy=np.vstack([marks.pitch_xy, [[ball["x_m"][0], ball["y_m"][0]]]]),
        labels=[*marks.labels, "o"],
        colors=[*marks.colors, BALL_COLOR],
        estimated=np.append(marks.is_estimated(), filled),
    )


def team_marks_factory(
    team_colors: dict[int, Color],
) -> Callable[[TrackTable], Marks]:
    """Marks colored by team, labeled by stitched player id.

    Prefix '-': no bib (keeper). Prefix '?', grey: a bib, but the team is still unsure.
    Rows added by `fill_gaps` (column `filled` > 0) are a hollow dot on the radar only.
    """

    def make(rows: TrackTable) -> Marks:
        teams = rows["team"].astype(np.int64)
        players = rows["player_track"].astype(np.int64)
        return Marks(
            xyxy=np.column_stack([rows["x1"], rows["y1"], rows["x2"], rows["y2"]]),
            pitch_xy=np.column_stack([rows["x_m"], rows["y_m"]]),
            labels=[_label(int(t), int(p)) for t, p in zip(teams, players, strict=True)],
            colors=[
                team_colors.get(int(t), UNSURE_COLOR if t == UNSURE_TEAM else NO_TEAM_COLOR)
                for t in teams
            ],
            estimated=(
                np.nan_to_num(rows["filled"]) > 0
                if "filled" in rows.columns
                else np.zeros(len(rows), dtype=bool)
            ),
        )

    return make


def _label(team: int, player: int) -> str:
    if team == UNSURE_TEAM:
        return f"?{player}"
    return f"{player}" if team >= 0 else f"-{player}"


def render_video(
    video: Path,
    table: TrackTable,
    template: PitchTemplate,
    out_path: Path,
    make_marks: Callable[[TrackTable], Marks],
    *,
    out_width: int = 1920,
    ball: TrackTable | None = None,
) -> int:
    """Draw every frame that has rows in `table` (and the ball, if given); returns the
    number of frames written."""
    frames = table["frame"].astype(np.int64)
    if len(frames) == 0:
        raise ValueError("Track table is empty: nothing to render")
    order = np.argsort(frames, kind="stable")
    unique, starts = np.unique(frames[order], return_index=True)
    rows_by_frame = dict(zip(unique.tolist(), np.split(order, starts[1:]), strict=True))
    ball_row: dict[int, int] = {}
    if ball is not None:
        ball_row = {int(f): i for i, f in enumerate(ball["frame"])}

    info = probe(video)
    first, last = int(unique[0]), int(unique[-1])
    stride = int(np.min(np.diff(unique))) if len(unique) > 1 else 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer: cv2.VideoWriter | None = None
    written = 0
    try:
        for frame in iter_frames(
            video, stride=stride, start_s=first / info.fps, end_s=(last + 1) / info.fps
        ):
            idx = rows_by_frame.get(frame.index)
            selected = np.zeros(len(table), dtype=bool)
            if idx is not None:
                selected[idx] = True
            marks = make_marks(table.filter(selected))
            if ball is not None and frame.index in ball_row:
                one = np.zeros(len(ball), dtype=bool)
                one[ball_row[frame.index]] = True
                marks = with_ball(marks, ball.filter(one))
            img = compose_frame(frame.image, template, marks, out_width=out_width)
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter.fourcc(*"mp4v"), info.fps / stride, (w, h)
                )
                if not writer.isOpened():
                    raise OSError(f"Cannot open video writer: {out_path}")
            writer.write(img)
            written += 1
    finally:
        if writer is not None:
            writer.release()
    return written
