"""One folder of outputs per video, grouped by match day: `outputs/<YYYYMMDD>/<video>/`.

Every step of the pipeline reads and writes inside the session folder, so another video
(the same day or another day) never overwrites one's calibration, detections, tracks or
analysis:

    outputs/
      .current                      session used last, e.g. 20261011/GX043492
      20261011/
        GX043492/
          session.json              the source video's path and the match day
          calibration.json (+ previews)
          detections.npz
          balls.npz                 ball candidates (detect-ball)
          poses.npz                 skeletons of the players near the ball (pose)
          ball.csv, events.csv      ball path, passes / shots / goals / tackles (events)
          events_review.json        corrections after checking events on video
          tracks.csv
          tracks_clean.csv, tracks_clean.meta.json, tracks_clean.mp4
          names.json                player names (real names: never committed)
          analysis/                 players.csv, ranking.pdf, report.html, heatmaps, ...
          frames/, debug/

A session is named `<YYYYMMDD>/<video name>`. The day comes from `--date`, else from a
session already made for that video, else from the date the camera wrote in the file
(only if its clock looks set), else it must be given. Commands with no video use the
session named with `--session` (the video name alone is enough if no other day has a
video of that name), else the one used last.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from pitch_eye.ingest.mp4 import recording_date

OUTPUTS = Path("outputs")
_CURRENT = ".current"
_UNSAFE = re.compile(r"[^\w.-]+", re.UNICODE)
_DAY = re.compile(r"^\d{8}$")


class SessionError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Session:
    root: Path  # outputs/<YYYYMMDD>/<video>

    @property
    def name(self) -> str:
        return f"{self.root.parent.name}/{self.root.name}"

    @property
    def day(self) -> str:
        return self.root.parent.name

    @property
    def calibration(self) -> Path:
        return self.root / "calibration.json"

    @property
    def detections(self) -> Path:
        return self.root / "detections.npz"

    @property
    def balls(self) -> Path:
        return self.root / "balls.npz"

    @property
    def poses(self) -> Path:
        return self.root / "poses.npz"

    @property
    def ball(self) -> Path:
        return self.root / "ball.csv"

    @property
    def events(self) -> Path:
        return self.root / "events.csv"

    @property
    def events_review(self) -> Path:
        return self.root / "events_review.json"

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
            json.dumps({"video": str(video.resolve()), "day": self.day}, indent=2)
        )

    def steps_done(self) -> list[str]:
        steps = {
            "calibrate": self.calibration,
            "detect": self.detections,
            "detect-ball": self.balls,
            "track": self.tracks,
            "clean": self.tracks_clean,
            "pose": self.poses,
            "events": self.events,
            "render": self.video_out,
            "analyze": self.analysis / "players.csv",
        }
        return [step for step, path in steps.items() if path.exists()]


_GOPRO_CHAPTER = re.compile(r"^(G[XHO])(\d{2})(\d{4})$")  # GX + chapter + recording


def previous_chapter(session: Session) -> Session | None:
    """The session of the previous chapter of the same GoPro recording, same day, if any
    (GX023494 -> GX013494): it ended the moment this one started."""
    match = _GOPRO_CHAPTER.match(session.root.name)
    if match is None or int(match.group(2)) <= 1:
        return None
    prefix, chapter, recording = match.groups()
    prev = session.root.parent / f"{prefix}{int(chapter) - 1:02d}{recording}"
    return Session(prev) if prev.is_dir() else None


def day_sessions(day: str, outputs: Path = OUTPUTS) -> list[Session]:
    """Sessions of a day in playing order: GoPro files by recording then chapter
    (GX013494, GX023494, GX013495), others by name after them."""

    def order(session: Session) -> tuple[int, int, int, str]:
        match = _GOPRO_CHAPTER.match(session.root.name)
        if match is None:
            return (1, 0, 0, session.root.name)
        return (0, int(match.group(3)), int(match.group(2)), session.root.name)

    root = outputs / parse_day(day)
    if not root.is_dir():
        return []
    return sorted((Session(d) for d in root.iterdir() if d.is_dir()), key=order)


def video_name(video: Path) -> str:
    name = _UNSAFE.sub("_", video.stem).strip("._")
    if not name:
        raise SessionError(f"Cannot make a session name from {video}")
    return name


def parse_day(text: str) -> str:
    """YYYYMMDD (also accepts YYYY-MM-DD); must be a real calendar day."""
    compact = text.replace("-", "")
    try:
        if not _DAY.match(compact):
            raise ValueError
        datetime.strptime(compact, "%Y%m%d")
    except ValueError:
        raise SessionError(f"Invalid date {text!r}: use YYYYMMDD, e.g. 20261011") from None
    return compact


def list_sessions(outputs: Path = OUTPUTS) -> list[Session]:
    if not outputs.is_dir():
        return []
    return sorted(
        (
            Session(video_dir)
            for day_dir in outputs.iterdir()
            if day_dir.is_dir() and _DAY.match(day_dir.name)
            for video_dir in day_dir.iterdir()
            if video_dir.is_dir() and not video_dir.name.startswith(".")
        ),
        key=lambda s: s.name,
    )


def current_session(outputs: Path = OUTPUTS) -> str | None:
    try:
        name = (outputs / _CURRENT).read_text().strip()
    except OSError:
        return None
    return name or None


def resolve_session(
    name: str | None,
    video: Path | None = None,
    day: str | None = None,
    outputs: Path = OUTPUTS,
    *,
    today: date | None = None,
) -> Session:
    """Session from `--session`, else the video (+ day), else the one used last.

    The chosen session becomes the current one.
    """
    if name is not None:
        session = _by_name(name, outputs)
    elif video is not None:
        session = _for_video(video, day, outputs, today)
    else:
        last = current_session(outputs)
        existing = list_sessions(outputs)
        if last is not None:
            session = _by_name(last, outputs)
        elif len(existing) == 1:
            session = existing[0]
        else:
            names = ", ".join(s.name for s in existing) or "none yet"
            raise SessionError(
                f"Which video? Pass --session (sessions: {names}) or start with "
                "'pitch-eye calibrate <video> --date YYYYMMDD'"
            )
    session.root.mkdir(parents=True, exist_ok=True)
    (outputs / _CURRENT).write_text(session.name + "\n")
    return session


def _by_name(name: str, outputs: Path) -> Session:
    parts = name.strip("/").split("/")
    if len(parts) == 2:
        day, video = parse_day(parts[0]), parts[1]
        if _UNSAFE.search(video) or video.startswith("."):
            raise SessionError(f"Invalid session name {name!r}")
        return Session(outputs / day / video)
    if len(parts) == 1 and parts[0] and not _UNSAFE.search(parts[0]):
        matches = [s for s in list_sessions(outputs) if s.root.name == parts[0]]
        if len(matches) == 1:
            return matches[0]
        if matches:
            options = ", ".join(s.name for s in matches)
            raise SessionError(f"{name!r} exists on several days ({options}): pass DAY/{name}")
        raise SessionError(f"No session {name!r}; see 'pitch-eye sessions'")
    raise SessionError(f"Invalid session name {name!r}: use YYYYMMDD/VIDEO")


def _for_video(video: Path, day: str | None, outputs: Path, today: date | None) -> Session:
    stem = video_name(video)
    if day is not None:
        return Session(outputs / parse_day(day) / stem)
    known = [s for s in list_sessions(outputs) if s.root.name == stem]
    if len(known) == 1:
        return known[0]
    if len(known) > 1:
        options = ", ".join(s.name for s in known)
        raise SessionError(f"{video.name} was used on several days ({options}): pass --date")
    recorded = recording_date(video, today)
    if recorded is not None:
        return Session(outputs / recorded.strftime("%Y%m%d") / stem)
    raise SessionError(
        f"Which day was {video.name} recorded? Pass --date YYYYMMDD (the camera's clock "
        "was not set, so the file does not tell)"
    )
