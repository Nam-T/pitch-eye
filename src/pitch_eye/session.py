"""One folder of outputs per video: `outputs/<session>/`.

Every step of the pipeline reads and writes inside the session folder, so a second video
never overwrites the first one's calibration, detections, tracks or analysis:

    outputs/
      .current                  name of the session used last
      GX043492/
        session.json            the source video's path
        calibration.json (+ previews)
        detections.npz
        tracks.csv
        tracks_clean.csv, tracks_clean.meta.json, tracks_clean.mp4
        names.json              player names (real names: never committed)
        analysis/               players.csv, ranking.pdf, report.html, heatmaps, ...
        frames/, debug/

The session name defaults to the video's file name without extension. Commands with no
video (track, clean, analyze) use the session named with `--session`, else the one used
last.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

OUTPUTS = Path("outputs")
_CURRENT = ".current"
_NAME_OK = re.compile(r"[^\w.-]+", re.UNICODE)


class SessionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Session:
    root: Path

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def calibration(self) -> Path:
        return self.root / "calibration.json"

    @property
    def detections(self) -> Path:
        return self.root / "detections.npz"

    @property
    def tracks(self) -> Path:
        return self.root / "tracks.csv"

    @property
    def tracks_clean(self) -> Path:
        return self.root / "tracks_clean.csv"

    @property
    def video_out(self) -> Path:
        return self.root / "tracks_clean.mp4"

    @property
    def names(self) -> Path:
        return self.root / "names.json"

    @property
    def analysis(self) -> Path:
        return self.root / "analysis"

    @property
    def frames(self) -> Path:
        return self.root / "frames"

    @property
    def video(self) -> Path | None:
        """The source video recorded for this session, if any and still there."""
        try:
            data = json.loads((self.root / "session.json").read_text())
        except (OSError, json.JSONDecodeError):
            return None
        path = Path(str(data.get("video", "")))
        return path if path.is_file() else None

    def remember_video(self, video: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "session.json").write_text(
            json.dumps({"video": str(video.resolve())}, indent=2)
        )

    def steps_done(self) -> list[str]:
        steps = {
            "calibrate": self.calibration,
            "detect": self.detections,
            "track": self.tracks,
            "clean": self.tracks_clean,
            "render": self.video_out,
            "analyze": self.analysis / "players.csv",
        }
        return [step for step, path in steps.items() if path.exists()]


def session_name(video: Path) -> str:
    name = _NAME_OK.sub("_", video.stem).strip("._")
    if not name:
        raise SessionError(f"Cannot make a session name from {video}")
    return name


def list_sessions(outputs: Path = OUTPUTS) -> list[Session]:
    if not outputs.is_dir():
        return []
    return sorted(
        (Session(p) for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda s: s.name,
    )


def current_session(outputs: Path = OUTPUTS) -> str | None:
    try:
        name = (outputs / _CURRENT).read_text().strip()
    except OSError:
        return None
    return name or None


def resolve_session(
    name: str | None, video: Path | None = None, outputs: Path = OUTPUTS
) -> Session:
    """Session from `--session`, else the video's name, else the one used last.

    The chosen session becomes the current one.
    """
    chosen = name or (session_name(video) if video is not None else current_session(outputs))
    if chosen is None:
        existing = list_sessions(outputs)
        if len(existing) == 1:
            chosen = existing[0].name
        else:
            names = ", ".join(s.name for s in existing) or "none yet"
            raise SessionError(
                f"Which video? Pass --session NAME (sessions: {names}) or start with "
                "'pitch-eye calibrate <video>'"
            )
    if _NAME_OK.search(chosen) or chosen.startswith("."):
        raise SessionError(f"Invalid session name {chosen!r}")
    session = Session(outputs / chosen)
    session.root.mkdir(parents=True, exist_ok=True)
    (outputs / _CURRENT).write_text(chosen + "\n")
    return session
