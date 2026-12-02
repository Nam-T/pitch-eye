"""Interactive OpenCV window for clicking pitch landmarks.

Controls (also shown in the window):
  left click   add a click for the current landmark (points: replace, lines: append)
  n / p        next / previous landmark
  u            undo last click of the current landmark
  c            clear the current landmark
  f            fit the model and show the pitch overlay
  o            toggle overlay
  t            show top-down (bird's-eye) view
  s            save and quit
  q / Esc      quit without saving
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from pitch_eye.calibration.fit import CalibrationError, FitReport, Observations, fit_camera_model
from pitch_eye.calibration.model import CameraModel
from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.calibration.render import BGRImage, draw_overlay, top_down_view


def _resize(image: BGRImage, size: tuple[int, int], interpolation: int) -> BGRImage:
    return np.asarray(cv2.resize(image, size, interpolation=interpolation), dtype=np.uint8)


WINDOW = "pitch-eye calibrate"
TOP_DOWN_WINDOW = "pitch-eye top-down"
_MAGNIFIER_SRC = 60  # half-size (full-res px) of the region under the cursor
_MAGNIFIER_OUT = 240

_HINTS: dict[str, str] = {
    "goal_left_post_near": "chan cot doc gan camera (cham dat)",
    "goal_left_post_far": "chan cot doc xa camera (cham dat)",
    "goal_right_post_near": "chan cot doc gan camera (cham dat)",
    "goal_right_post_far": "chan cot doc xa camera (cham dat)",
    "center_spot": "cham giua san (neu co ke)",
}


@dataclass(frozen=True, slots=True)
class Landmark:
    name: str
    kind: Literal["point", "line"]


@dataclass(slots=True)
class CalibrationSession:
    image: BGRImage
    template: PitchTemplate
    observations: Observations = field(default_factory=Observations)
    model: CameraModel | None = None
    report: FitReport | None = None


def _is_near_side(name: str) -> bool:
    """Landmarks on the near sideline, usually hidden below/behind the camera.

    Goal posts are excluded: the near post stands inside the pitch and stays visible.
    """
    return name == "sideline_near" or name.startswith(("corner_near", "halfway_near"))


def _landmarks(template: PitchTemplate) -> list[Landmark]:
    """Click order: lines, then points; near-sideline landmarks last (often not visible)."""
    lines = [Landmark(n, "line") for n in template.lines()]
    points = [Landmark(n, "point") for n in template.keypoints()]
    ordered = lines + points
    return [lm for lm in ordered if not _is_near_side(lm.name)] + [
        lm for lm in ordered if _is_near_side(lm.name)
    ]


class _CalibrationWindow:
    def __init__(
        self,
        session: CalibrationSession,
        display_width: int,
        on_change: Callable[[Observations], None] | None = None,
    ) -> None:
        self.s = session
        self._on_change = on_change
        h, w = session.image.shape[:2]
        self.scale = min(1.0, display_width / w)
        self.display_size = (round(w * self.scale), round(h * self.scale))
        self.landmarks = _landmarks(session.template)
        self.current = 0
        self.cursor: tuple[int, int] | None = None
        self.show_overlay = False
        self.status = "Click diem tren vach dang chon. Nhan f de fit."
        self._base = _resize(session.image, self.display_size, cv2.INTER_AREA)
        self._overlay: BGRImage | None = None

    # ---- input -------------------------------------------------------------
    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        full = (x / self.scale, y / self.scale)
        self.cursor = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        lm = self.landmarks[self.current]
        obs = self.s.observations
        if lm.kind == "point":
            obs.points[lm.name] = full
            self._advance()
        else:
            obs.lines.setdefault(lm.name, []).append(full)
        self._changed()

    def on_key(self, key: int) -> Literal["continue", "save", "quit"]:
        lm = self.landmarks[self.current]
        obs = self.s.observations
        if key in (ord("q"), 27):
            return "quit"
        if key == ord("s"):
            if self.s.model is None:
                self.status = "Chua fit: nhan f truoc khi luu."
                return "continue"
            return "save"
        if key == ord("n"):
            self._advance()
        elif key == ord("p"):
            self.current = (self.current - 1) % len(self.landmarks)
        elif key == ord("u"):
            if lm.kind == "point":
                obs.points.pop(lm.name, None)
            elif obs.lines.get(lm.name):
                obs.lines[lm.name].pop()
            self._changed()
        elif key == ord("c"):
            obs.points.pop(lm.name, None)
            obs.lines.pop(lm.name, None)
            self._changed()
        elif key == ord("f"):
            self._fit()
        elif key == ord("o"):
            self.show_overlay = not self.show_overlay
        elif key == ord("t") and self.s.model is not None:
            cv2.imshow(TOP_DOWN_WINDOW, top_down_view(self.s.image, self.s.model, self.s.template))
        return "continue"

    def _changed(self) -> None:
        if self._on_change is None:
            return
        try:
            self._on_change(self.s.observations)
        except OSError as exc:
            self.status = f"Khong autosave duoc click: {exc}"
            print(f"[autosave] {exc}")

    def _advance(self) -> None:
        self.current = (self.current + 1) % len(self.landmarks)

    def _fit(self) -> None:
        obs = self.s.observations
        obs.lines = {k: v for k, v in obs.lines.items() if v}
        h, w = self.s.image.shape[:2]
        try:
            model, report = fit_camera_model(obs, self.s.template, (w, h))
        except CalibrationError as exc:
            self.status = "Fit loi: thieu moc (xem terminal)"
            print(f"[fit] {exc}")
            return
        except Exception:  # never lose the user's clicks to an unexpected bug
            self.status = "Fit loi khong mong doi (xem terminal). Click van duoc giu."
            traceback.print_exc()
            return
        self.s.model, self.s.report = model, report
        try:
            overlay = draw_overlay(self.s.image, model, self.s.template)
            self._overlay = _resize(overlay, self.display_size, cv2.INTER_AREA)
        except Exception:
            self._overlay = None
            self.status = "Fit xong nhung loi khi ve overlay (xem terminal)."
            traceback.print_exc()
            print("[fit]\n" + report.summary())
            return
        self.show_overlay = True
        self.status = (
            f"Fit OK: sai so TB {report.rms_m:.2f}m, max {report.max_m:.2f}m (xem terminal)"
        )
        print("[fit]\n" + report.summary())

    # ---- rendering ---------------------------------------------------------
    def render(self) -> BGRImage:
        base = self._overlay if self.show_overlay and self._overlay is not None else self._base
        canvas = base.copy()
        self._draw_clicks(canvas)
        self._draw_panel(canvas)
        self._draw_magnifier(canvas)
        return canvas

    def _draw_clicks(self, canvas: BGRImage) -> None:
        current = self.landmarks[self.current].name
        obs = self.s.observations
        for name, pts in obs.lines.items():
            color = (0, 255, 0) if name == current else (0, 160, 0)
            for x, y in pts:
                cv2.circle(canvas, (round(x * self.scale), round(y * self.scale)), 4, color, -1)
        for name, (x, y) in obs.points.items():
            color = (0, 0, 255) if name == current else (0, 0, 160)
            c = (round(x * self.scale), round(y * self.scale))
            cv2.drawMarker(canvas, c, color, cv2.MARKER_CROSS, 14, 2)
            cv2.putText(canvas, name, (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def _draw_panel(self, canvas: BGRImage) -> None:
        obs = self.s.observations
        rows: list[tuple[str, tuple[int, int, int]]] = []
        for i, lm in enumerate(self.landmarks):
            if lm.kind == "line":
                state = f"{len(obs.lines.get(lm.name, []))} diem"
            else:
                state = "x" if lm.name in obs.points else "-"
            marker = ">" if i == self.current else " "
            color = (0, 255, 255) if i == self.current else (230, 230, 230)
            rows.append((f"{marker} [{lm.kind[0].upper()}] {lm.name}: {state}", color))
        lm = self.landmarks[self.current]
        hint = _HINTS.get(lm.name, "click nhieu diem doc vach" if lm.kind == "line" else "")
        rows += [
            ("", (0, 0, 0)),
            (f"Dang chon: {lm.name} {('- ' + hint) if hint else ''}", (0, 255, 255)),
            ("n/p: doi moc  u: undo  c: xoa  f: fit  o: overlay  t: top-down", (200, 200, 200)),
            ("s: luu  q: thoat", (200, 200, 200)),
            (self.status, (0, 200, 255)),
        ]
        box_h = 18 * len(rows) + 12
        sub = canvas[0:box_h, 0:560]
        canvas[0:box_h, 0:560] = (sub * 0.35).astype(np.uint8)
        for i, (text, color) in enumerate(rows):
            cv2.putText(
                canvas,
                text,
                (8, 20 + 18 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_magnifier(self, canvas: BGRImage) -> None:
        if self.cursor is None:
            return
        img = self.s.image
        cx, cy = round(self.cursor[0] / self.scale), round(self.cursor[1] / self.scale)
        r = _MAGNIFIER_SRC
        h, w = img.shape[:2]
        # Clamp the crop inside the image (no full-frame copy on every redraw).
        x0 = min(max(cx - r, 0), w - 2 * r)
        y0 = min(max(cy - r, 0), h - 2 * r)
        patch = img[y0 : y0 + 2 * r, x0 : x0 + 2 * r]
        zoom = _resize(patch, (_MAGNIFIER_OUT, _MAGNIFIER_OUT), cv2.INTER_NEAREST)
        factor = _MAGNIFIER_OUT / (2 * r)
        marker = (round((cx - x0) * factor), round((cy - y0) * factor))
        cv2.drawMarker(zoom, marker, (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
        w = canvas.shape[1]
        canvas[0:_MAGNIFIER_OUT, w - _MAGNIFIER_OUT : w] = zoom
        cv2.rectangle(
            canvas, (w - _MAGNIFIER_OUT, 0), (w - 1, _MAGNIFIER_OUT - 1), (255, 255, 255), 1
        )


def run_calibration_ui(
    session: CalibrationSession,
    *,
    display_width: int = 1600,
    on_change: Callable[[Observations], None] | None = None,
) -> CalibrationSession | None:
    """Block until the user saves (returns the session) or quits (returns None).

    `on_change` is called after every click / undo / clear (used for autosave).
    """
    window = _CalibrationWindow(session, display_width, on_change)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, window.on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, window.render())
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return None
                continue
            action = window.on_key(key)
            if action == "save":
                return session
            if action == "quit":
                return None
    finally:
        cv2.destroyAllWindows()
