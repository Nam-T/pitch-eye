import struct
from datetime import date, datetime
from pathlib import Path

import pytest

from pitch_eye.cli import main
from pitch_eye.ingest.mp4 import mp4_creation_time, recording_date
from pitch_eye.session import (
    Session,
    SessionError,
    current_session,
    day_sessions,
    list_sessions,
    parse_day,
    previous_chapter,
    resolve_session,
    video_name,
)

TODAY = date(2026, 12, 3)


def _mp4(path: Path, created: datetime) -> Path:
    """Smallest file with a moov/mvhd box carrying `created` (version 0)."""
    seconds = int((created - datetime(1904, 1, 1)).total_seconds())
    mvhd_payload = b"\x00\x00\x00\x00" + struct.pack(">II", seconds, seconds) + b"\x00" * 88
    mvhd = struct.pack(">I4s", 8 + len(mvhd_payload), b"mvhd") + mvhd_payload
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    ftyp = struct.pack(">I4s", 16, b"ftyp") + b"mp42\x00\x00\x00\x00"
    path.write_bytes(ftyp + moov)
    return path


def test_video_name_comes_from_the_file() -> None:
    assert video_name(Path("/videos/GX043492.MP4")) == "GX043492"
    assert video_name(Path("trận thứ 3 (sân B).mp4")) == "trận_thứ_3_sân_B"


def test_day_must_be_a_real_date() -> None:
    assert parse_day("20261011") == parse_day("2026-10-11") == "20261011"
    for bad in ("2026101", "20261341", "../x", "yesterday"):
        with pytest.raises(SessionError, match="Invalid date"):
            parse_day(bad)


def test_videos_are_grouped_by_day_and_the_last_one_is_remembered(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    first = resolve_session(None, Path("a/GX01.MP4"), "20261011", out)
    second = resolve_session(None, Path("b/GX02.MP4"), "20261012", out)
    third = resolve_session(None, Path("b/GX03.MP4"), "20261012", out)
    assert first.root == out / "20261011" / "GX01"
    assert second.root == out / "20261012" / "GX02" and third.day == "20261012"
    assert current_session(out) == "20261012/GX03"
    assert resolve_session(None, None, None, out).name == "20261012/GX03"  # the last one
    assert resolve_session("GX01", None, None, out).name == "20261011/GX01"  # unique name
    assert resolve_session("20261012/GX02", None, None, out).name == "20261012/GX02"
    # the same video again needs no date: its session is found
    assert resolve_session(None, Path("a/GX01.MP4"), None, out) == first
    assert [s.name for s in list_sessions(out)] == [
        "20261011/GX01",
        "20261012/GX02",
        "20261012/GX03",
    ]


def test_ambiguous_or_unsafe_choices_are_refused(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "20261011" / "GX01").mkdir(parents=True)
    assert resolve_session(None, None, None, out).name == "20261011/GX01"  # the only one
    (out / ".current").unlink()
    (out / "20261012" / "GX01").mkdir(parents=True)  # GoPro restarts file numbers
    with pytest.raises(SessionError, match="20261011/GX01, 20261012/GX01"):
        resolve_session(None, None, None, out)
    with pytest.raises(SessionError, match="several days"):
        resolve_session("GX01", None, None, out)
    with pytest.raises(SessionError, match="--date"):
        resolve_session(None, Path("GX01.MP4"), None, out)
    for bad in ("../elsewhere", "20261011/../x", "a/b/c"):
        with pytest.raises(SessionError, match="Invalid"):
            resolve_session(bad, None, None, out)


def test_day_is_read_from_the_file_only_if_the_camera_clock_was_set(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    good = _mp4(tmp_path / "GX10.MP4", datetime(2026, 10, 11, 16, 5))
    unset = _mp4(tmp_path / "GX11.MP4", datetime(2016, 1, 1, 0, 31))
    future = _mp4(tmp_path / "GX12.MP4", datetime(2030, 1, 1))
    assert mp4_creation_time(good) == datetime(2026, 10, 11, 16, 5)
    assert recording_date(unset, TODAY) is None and recording_date(future, TODAY) is None
    assert resolve_session(None, good, None, out, today=TODAY).name == "20261011/GX10"
    with pytest.raises(SessionError, match="--date"):
        resolve_session(None, unset, None, out, today=TODAY)
    assert mp4_creation_time(tmp_path / "missing.MP4") is None


def test_session_remembers_its_video(tmp_path: Path) -> None:
    video = tmp_path / "GX01.MP4"
    video.write_bytes(b"")
    session = resolve_session(None, video, "20261011", tmp_path / "outputs")
    assert session.video is None
    session.remember_video(video)
    assert session.video == video.resolve()
    assert session.steps_done() == []


def test_cli_detect_on_a_new_video_explains_the_missing_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "GX09.MP4"
    video.write_bytes(b"")
    assert main(["detect", str(video)]) == 1
    assert "--date" in capsys.readouterr().err  # no clock, no date: ask
    assert main(["detect", str(video), "--date", "20261011"]) == 1
    err = capsys.readouterr().err
    assert "outputs/20261011/GX09/calibration.json" in err and "pitch-eye calibrate" in err
    assert (tmp_path / "outputs" / "20261011" / "GX09" / "session.json").is_file()
    assert main(["sessions"]) == 0
    assert "20261011/GX09" in capsys.readouterr().out


def test_previous_gopro_chapter_of_the_same_day(tmp_path: Path) -> None:
    day = tmp_path / "20261117"
    (day / "GX013494").mkdir(parents=True)
    (day / "GX023494").mkdir()
    (day / "GX033494").mkdir()
    prev = previous_chapter(Session(day / "GX023494"))
    assert prev is not None and prev.root.name == "GX013494"
    assert previous_chapter(Session(day / "GX013494")) is None
    assert previous_chapter(Session(day / "GX053494")) is None  # no GX04 session


def test_day_sessions_in_playing_order(tmp_path: Path) -> None:
    day = tmp_path / "20261117"
    for name in ("GX013495", "GX023494", "clip", "GX013494"):
        (day / name).mkdir(parents=True)
    names = [s.root.name for s in day_sessions("20261117", tmp_path)]
    assert names == ["GX013494", "GX023494", "GX013495", "clip"]
