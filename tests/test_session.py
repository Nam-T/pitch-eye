from pathlib import Path

import pytest

from pitch_eye.cli import main
from pitch_eye.session import (
    SessionError,
    current_session,
    list_sessions,
    resolve_session,
    session_name,
)


def test_session_name_comes_from_the_video_file() -> None:
    assert session_name(Path("/videos/GX043492.MP4")) == "GX043492"
    assert session_name(Path("trận thứ 3 (sân B).mp4")) == "trận_thứ_3_sân_B"


def test_each_video_gets_its_own_folder_and_the_last_one_is_remembered(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    first = resolve_session(None, Path("a/GX01.MP4"), out)
    second = resolve_session(None, Path("b/GX02.MP4"), out)
    assert first.root == out / "GX01" and second.root == out / "GX02"
    assert first.tracks != second.tracks
    assert current_session(out) == "GX02"
    assert resolve_session(None, None, out).name == "GX02"  # no video: the last one
    assert resolve_session("GX01", None, out).name == "GX01"
    assert [s.name for s in list_sessions(out)] == ["GX01", "GX02"]


def test_without_a_last_session_the_choice_must_be_clear(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "GX01").mkdir(parents=True)
    assert resolve_session(None, None, out).name == "GX01"  # the only one
    (out / ".current").unlink()
    (out / "GX02").mkdir()
    with pytest.raises(SessionError, match="GX01, GX02"):
        resolve_session(None, None, out)
    with pytest.raises(SessionError, match="Invalid"):
        resolve_session("../elsewhere", None, out)


def test_session_remembers_its_video(tmp_path: Path) -> None:
    video = tmp_path / "GX01.MP4"
    video.write_bytes(b"")
    session = resolve_session(None, video, tmp_path / "outputs")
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
    err = capsys.readouterr().err
    assert "outputs/GX09/calibration.json" in err and "pitch-eye calibrate" in err
    assert (tmp_path / "outputs" / "GX09" / "session.json").is_file()
    assert main(["sessions"]) == 0
    assert "GX09" in capsys.readouterr().out
