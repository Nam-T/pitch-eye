"""Command-line entry point: `pitch-eye <command>`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2

from pitch_eye.calibration import (
    DEFAULT_PITCH,
    Calibration,
    CalibrationError,
    Observations,
    PitchTemplate,
    draft_path,
    draw_overlay,
    fit_camera_model,
    load_calibration,
    load_draft,
    pitch_mask,
    save_calibration,
    save_draft,
    top_down_view,
)
from pitch_eye.ingest import VideoOpenError, extract_frames, iter_frames, probe
from pitch_eye.ingest.video import BGRImage
from pitch_eye.session import (
    Session,
    SessionError,
    current_session,
    day_sessions,
    list_sessions,
    parse_day,
    previous_chapter,
    resolve_session,
)

if TYPE_CHECKING:
    from pitch_eye.analytics.events import Event
    from pitch_eye.analytics.names import Names
    from pitch_eye.tracking.carry import PreviousPlayer
    from pitch_eye.tracking.clean import CleanResult
    from pitch_eye.tracking.table import TrackTable


def _cmd_info(args: argparse.Namespace) -> int:
    info = probe(args.video)
    print(f"file:       {info.path}")
    print(f"resolution: {info.width}x{info.height}")
    print(f"fps:        {info.fps:.3f}")
    print(f"frames:     {info.frame_count}")
    print(f"duration:   {info.duration_s:.1f}s")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    paths = extract_frames(
        args.video, args.out, every_s=args.every, start_s=args.start, end_s=args.end
    )
    print(f"Wrote {len(paths)} frames to {args.out}")
    return 0


def _read_frame_at(video: Path, at_s: float) -> BGRImage:
    frame = next(iter_frames(video, start_s=at_s), None)
    if frame is None:
        raise VideoOpenError(f"No frame at {at_s}s in {video}")
    return frame.image


def _write_previews(out: Path, calib: Calibration, image: BGRImage) -> list[Path]:
    stem = out.with_suffix("")
    previews = {
        Path(f"{stem}_overlay.jpg"): draw_overlay(image, calib.model, calib.template),
        Path(f"{stem}_topdown.jpg"): top_down_view(image, calib.model, calib.template),
        Path(f"{stem}_mask.png"): pitch_mask(calib.model, calib.template),
    }
    for path, img in previews.items():
        if not cv2.imwrite(str(path), img):
            raise OSError(f"Failed to write {path}")
    return list(previews)


def _describe_pitch(t: PitchTemplate) -> str:
    goal = f", goal {t.goal_width_m:g}m" if t.goal_width_m is not None else ""
    return f"{t.length_m:g}x{t.width_m:g}m{goal}"


def _resolve_pitch(args: argparse.Namespace, base: PitchTemplate) -> PitchTemplate:
    """Pitch size priority: command-line flag > `base` (saved file or DEFAULT_PITCH)."""
    overrides = {
        field: value
        for field, value in (
            ("length_m", args.length),
            ("width_m", args.width),
            ("goal_width_m", args.goal_width),
        )
        if value is not None
    }
    return dataclasses.replace(base, **overrides)


def _load_previous_clicks(
    args: argparse.Namespace, draft: Path
) -> tuple[PitchTemplate, Observations] | None:
    """Clicks to start from: autosaved draft first, then (with --resume) the saved file."""
    if args.fresh:
        return None
    if draft.is_file():
        template, observations = load_draft(draft)
        print(f"Continuing from autosaved clicks: {draft} (use --fresh to start over)")
        return template, observations
    if args.resume:
        if not args.out.is_file():
            print(f"warning: --resume but {args.out} does not exist; starting fresh")
            return None
        previous = load_calibration(args.out)
        return previous.template, previous.observations
    return None


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from pitch_eye.calibration.ui import CalibrationSession, run_calibration_ui

    draft = draft_path(args.out)
    previous = _load_previous_clicks(args, draft)
    template = _resolve_pitch(args, previous[0] if previous else DEFAULT_PITCH)
    print(f"Pitch: {_describe_pitch(template)}")
    observations = Observations()
    if previous is not None:
        observations = previous[1]
        observations.points = {
            k: v for k, v in observations.points.items() if k in template.keypoints()
        }
        observations.lines = {k: v for k, v in observations.lines.items() if k in template.lines()}

    image = _read_frame_at(args.video, args.at)
    session = run_calibration_ui(
        CalibrationSession(image=image, template=template, observations=observations),
        display_width=args.display_width,
        on_change=lambda obs: save_draft(draft, template, obs),
    )
    if session is None or session.model is None:
        if draft.is_file():
            print(f"Not saved. Your clicks are kept in {draft}; rerun calibrate to continue.")
        else:
            print("Calibration cancelled, nothing saved.")
        return 1

    calib = Calibration(
        model=session.model,
        template=template,
        observations=session.observations,
        report=session.report,
        source_video=args.video.name,
        source_time_s=args.at,
    )
    save_calibration(args.out, calib)
    previews = _write_previews(args.out, calib, image)
    draft.unlink(missing_ok=True)
    print(f"Saved {args.out}")
    for p in previews:
        print(f"  preview: {p}")
    return 0


def _cmd_refit(args: argparse.Namespace) -> int:
    """Re-run the fit from the clicks stored in a calibration file (no GUI)."""
    previous = load_calibration(args.calibration)
    template = _resolve_pitch(args, previous.template)
    if template != previous.template:
        print(f"Pitch: {_describe_pitch(previous.template)} -> {_describe_pitch(template)}")
    h, w = previous.model.image_height, previous.model.image_width
    model, report = fit_camera_model(previous.observations, template, (w, h))
    calib = Calibration(
        model,
        template,
        previous.observations,
        report,
        previous.source_video,
        previous.source_time_s,
    )
    save_calibration(args.calibration, calib)
    print(report.summary())
    if args.video:
        at = args.at if args.at is not None else (previous.source_time_s or 0.0)
        for p in _write_previews(args.calibration, calib, _read_frame_at(args.video, at)):
            print(f"  preview: {p}")
    return 0


def _add_pitch_args(parser: argparse.ArgumentParser, *, fallback: str) -> None:
    group = parser.add_argument_group("pitch size", f"Omitted flags use {fallback}.")
    group.add_argument("--length", type=float, default=None, help="Pitch length (m)")
    group.add_argument("--width", type=float, default=None, help="Pitch width (m)")
    group.add_argument("--goal-width", type=float, default=None, help="Goal width (m)")


def _cmd_detect_ball(args: argparse.Namespace) -> int:
    from pitch_eye.detection.ball import detect_balls
    from pitch_eye.detection.detections import BALL_CLASS
    from pitch_eye.detection.detector import PlayerDetector

    calib = load_calibration(args.calibration)
    detector = PlayerDetector(args.weights, imgsz=args.imgsz, conf=args.conf, classes=(BALL_CLASS,))
    info = probe(args.video)
    end_s = args.end if args.end is not None else info.duration_s
    total = max(1, round((end_s - args.start) * info.fps / args.stride))
    print(f"Ball candidates in {args.video.name}, ~{total} frames, imgsz {args.imgsz}")
    t0 = time.perf_counter()

    def progress(n: int, n_found: int) -> None:
        if n % 300 == 0 or n == total:
            fps = n / (time.perf_counter() - t0)
            eta = (total - n) / fps if fps > 0 else 0.0
            print(f"  {n}/{total} frames, {fps:.1f} fps, ~{eta / 60:.0f} min left", flush=True)

    balls = detect_balls(
        args.video,
        calib,
        detector,
        start_s=args.start,
        end_s=args.end,
        stride=args.stride,
        progress=progress,
    )
    balls.save(args.out)
    print(f"Done: {len(balls)} candidates in {len(balls.frame_index)} frames -> {args.out}")
    return 0


def _cmd_pose(args: argparse.Namespace) -> int:
    from pitch_eye.detection.ball import BallCandidates
    from pitch_eye.detection.cache import DetectionCache
    from pitch_eye.detection.pose import PoseConfig, YoloPose, poses_near_ball
    from pitch_eye.ingest import iter_frames, probe
    from pitch_eye.tracking.ball import ball_track
    from pitch_eye.tracking.table import TrackTable

    if args.video is None:
        raise SessionError("No video recorded for this session: pass the video path")
    for path, step in ((args.balls, "detect-ball"), (args.tracks, "clean")):
        if not path.is_file():
            raise SessionError(f"No {path}: run 'pitch-eye {step}' first")
    calib = load_calibration(args.calibration)
    ball = ball_track(
        BallCandidates.load(args.balls), DetectionCache.load(args.detections), calib.model
    )
    info = probe(args.video)
    estimator = YoloPose(args.weights, imgsz=args.imgsz)
    total = round((min(args.end or info.duration_s, info.duration_s) - args.start) * info.fps)
    print(f"Pose: {args.video.name} on {estimator.device}, ~{total} frames")

    def progress(n: int, found: int) -> None:
        if n % 300 == 0:
            print(f"  frame {n}/{total}: {found} skeletons", flush=True)

    poses = poses_near_ball(
        iter_frames(args.video, start_s=args.start, end_s=args.end),
        TrackTable.read_csv(args.tracks),
        ball,
        estimator,
        video=str(args.video),
        fps=info.fps,
        cfg=PoseConfig(near_m=args.near),
        progress=progress,
    )
    poses.save(args.out)
    print(f"Done: {len(poses)} skeletons in {len(set(poses.frame.tolist()))} frames -> {args.out}")
    return 0


def _cmd_events(args: argparse.Namespace) -> int:
    from collections import Counter

    from pitch_eye.analytics.events import detect_events, write_events
    from pitch_eye.detection.ball import BallCandidates
    from pitch_eye.detection.cache import DetectionCache
    from pitch_eye.detection.pose import Poses
    from pitch_eye.tracking.ball import ball_track
    from pitch_eye.tracking.table import TrackTable

    calib = load_calibration(args.calibration)
    for path, step in ((args.balls, "detect-ball"), (args.tracks, "clean")):
        if not path.is_file():
            raise SessionError(f"No {path}: run 'pitch-eye {step}' first")
    poses = Poses.load(args.poses) if args.poses is not None and args.poses.is_file() else None
    if poses is None:
        print("No skeletons: possessions by distance (run 'pitch-eye pose' for touches)")
    else:
        print(f"Touches from {len(poses)} skeletons in {args.poses}")
    ball = ball_track(
        BallCandidates.load(args.balls),
        DetectionCache.load(args.detections),
        calib.model,
        poses=poses,
    )
    ball.write_csv(args.ball_out)
    measured = int((ball["filled"] == 0).sum())
    print(f"Ball: {measured} frames measured, {len(ball) - measured} filled -> {args.ball_out}")
    found = detect_events(TrackTable.read_csv(args.tracks), ball, calib.template, poses=poses)
    write_events(args.out, found.events)
    kinds = Counter(f"{e.kind} {e.outcome}" for e in found.events)
    print(
        f"{len(found.possessions)} possessions, keepers' teams {found.keeper_team}: "
        + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        + f" -> {args.out}"
    )
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    from pitch_eye.detection.detector import PlayerDetector
    from pitch_eye.tracking.pipeline import detect_video

    if not args.calibration.is_file():
        raise SessionError(
            f"No calibration at {args.calibration}: run 'pitch-eye calibrate {args.video}', or "
            "pass --calibration outputs/<DAY>/<VIDEO>/calibration.json if the camera stood "
            "exactly where it did for that video"
        )
    calib = load_calibration(args.calibration)
    detector = PlayerDetector(args.weights, imgsz=args.imgsz, conf=args.conf)
    info = probe(args.video)
    end_s = args.end if args.end is not None else info.duration_s
    total = max(1, round((end_s - args.start) * info.fps / args.stride))
    print(
        f"Detecting {args.video.name} [{args.start:.0f}s-{end_s:.0f}s], ~{total} frames, "
        f"imgsz {args.imgsz}, device {detector.device}"
    )
    t0 = time.perf_counter()

    def progress(n: int, n_raw: int) -> None:
        if n % 60 == 0 or n == total:
            fps = n / (time.perf_counter() - t0)
            eta = (total - n) / fps if fps > 0 else 0.0
            print(
                f"  {n}/{total} frames, {fps:.1f} fps, raw {n_raw}, ~{eta / 60:.0f} min left",
                flush=True,
            )

    cache = detect_video(
        args.video,
        calib,
        detector,
        start_s=args.start,
        end_s=args.end,
        stride=args.stride,
        progress=progress,
    )
    cache.save(args.out)
    print(
        f"Done: {len(cache.frame_index)} frames, {len(cache)} on-pitch detections "
        f"in {time.perf_counter() - t0:.0f}s -> {args.out}"
    )
    return 0


def _cmd_track(args: argparse.Namespace) -> int:
    from pitch_eye.detection.cache import DetectionCache
    from pitch_eye.tracking.pipeline import (
        TracksCsvWriter,
        team_model_from_detections,
        track_detections,
    )

    calib = load_calibration(args.calibration)
    cache = DetectionCache.load(args.detections)
    team_model = None
    if not args.no_teams:
        team_model = team_model_from_detections(cache)
        print(f"Bib colors: {team_model.names[0]} / {team_model.names[1]} (team-aware matching)")
    t0 = time.perf_counter()
    track_ids: set[int] = set()
    with TracksCsvWriter(args.out) as writer:
        for ft in track_detections(cache, calib, team_model):
            writer.write(ft)
            track_ids.update(int(t) for t in ft.tracks.track_id)
    print(
        f"Tracked {len(cache.frame_index)} frames in {time.perf_counter() - t0:.0f}s: "
        f"{len(track_ids)} track ids -> {args.out}"
    )
    return 0


def _substitution(text: str) -> tuple[int, float, int | None]:
    """`TEAM@TIME[=ID]` -> (team, seconds, id coming on); TIME is seconds or m:ss(.s)."""
    team, sep, rest = text.partition("@")
    when, has_id, incoming = rest.partition("=")
    try:
        if not sep or team.strip() not in ("0", "1"):
            raise ValueError
        minutes, _, seconds = when.rpartition(":")
        time_s = float(minutes or 0) * 60 + float(seconds)
        player = int(incoming) if has_id else None
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            f"expected TEAM@TIME[=ID] (e.g. 0@2:06 or 0@3:32=254), got {text!r}"
        ) from err
    if time_s < 0:
        raise argparse.ArgumentTypeError(f"negative time in {text!r}")
    return int(team), time_s, player


def _previous_video(
    args: argparse.Namespace, closed_until: float | None
) -> tuple[list[PreviousPlayer], Session | None]:
    """Players at the end of the previous video of the match (`--after`, else the previous
    GoPro chapter of the session), when the roster is closed."""
    from pitch_eye.tracking.carry import previous_players
    from pitch_eye.tracking.table import TrackTable

    root: Path | None = getattr(args, "session_root", None)
    if args.no_after:
        return [], None
    if args.after is not None:
        prev: Session | None = resolve_session(args.after)
    else:
        prev = previous_chapter(Session(root)) if root is not None else None
    if prev is None:
        return [], None
    if closed_until is None:
        print(f"Previous video {prev.name} not used: needs --no-subs-before or --sub")
        return [], None
    if not prev.tracks_clean.is_file():
        print(f"Previous video {prev.name} has no {prev.tracks_clean.name}: not carried over")
        return [], None
    print(f"Carrying players over from the end of {prev.name} ...")
    players = previous_players(TrackTable.read_csv(prev.tracks_clean), prev.video)
    if prev.video is None:
        print(f"  {prev.name}: source video not found, appearance unknown")
    return players, prev


def _carry_names(
    prev: Session, args: argparse.Namespace, previous: list[PreviousPlayer], out: CleanResult
) -> None:
    """Names of players seen in the previous video (and team names) into this session's
    names file."""
    from pitch_eye.analytics.names import load_names
    from pitch_eye.tracking.carry import carry_over

    root: Path | None = getattr(args, "session_root", None)
    if root is None or not prev.names.is_file():
        return
    old = load_names(prev.names)
    here = Session(root).names
    data: dict[str, Any] = json.loads(here.read_text(encoding="utf-8")) if here.is_file() else {}
    players: dict[str, str] = data.setdefault("players", {})
    teams: dict[str, str] = data.setdefault("teams", {})
    ids = set(out.stitch.player_track.values())
    team_before = {p.player: p.team for p in previous}
    for player in sorted(ids & set(old.players)):  # carried over, or back on (--sub =ID)
        players[str(player)] = old.players[player]
    # Back on after sitting out the previous video: their name is in an earlier one.
    back = {i for _, _, i in args.sub if i is not None and i in ids and str(i) not in players}
    earlier = day_sessions(prev.root.parent.name, prev.root.parent.parent)
    for session in reversed(earlier[: earlier.index(prev)] if prev in earlier else []):
        if not back or not session.names.is_file():
            continue
        named = load_names(session.names).players
        for player in sorted(back & set(named)):
            players[str(player)] = named[player]
            back.discard(player)
    for c in carry_over(previous, out.team_model):
        before = team_before[c.player]
        if c.group >= 0 and before in old.teams:  # team numbers differ between videos
            teams.setdefault(str(c.group), old.teams[before])
    here.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Names of {len(players)} players carried over from {prev.names} -> {here}")


def _cmd_clean(args: argparse.Namespace) -> int:
    from pitch_eye.calibration.pitch import DEFAULT_PITCH
    from pitch_eye.tracking.clean import clean_tracks
    from pitch_eye.tracking.identity import IdentityConfig
    from pitch_eye.tracking.roster import Substitution
    from pitch_eye.tracking.table import TrackTable
    from pitch_eye.tracking.teams import NO_TEAM, UNSURE_TEAM

    subs = tuple(Substitution(team, time_s, player) for team, time_s, player in args.sub)
    closed_until = args.no_subs_before
    if subs:
        # Substitutions given: the roster is known for the whole video.
        if closed_until is not None and closed_until > min(s.time_s for s in subs):
            raise SystemExit("--no-subs-before is later than a --sub: drop one of them")
        closed_until = math.inf

    previous, prev_session = _previous_video(args, closed_until)
    pitch = load_calibration(args.calibration).template if args.calibration.is_file() else None
    if pitch is None:
        print(f"{args.calibration} not found: using default pitch {DEFAULT_PITCH}")
    pitch = pitch or DEFAULT_PITCH
    out = clean_tracks(
        TrackTable.read_csv(args.tracks),
        pitch,
        args.video,
        identity=IdentityConfig(no_new_players_before_s=closed_until),
        subs=subs,
        previous=previous,
        fill=not args.no_fill,
        smooth=not args.no_smooth,
    )
    result, clean, team_model = out.stitch, out.table, out.team_model
    splits, duplicates, handovers, cfg = (
        out.splits,
        out.duplicates,
        out.handovers,
        out.stitch_config,
    )
    summaries = out.summaries
    clean.write_csv(args.out)
    if prev_session is not None and previous:
        _carry_names(prev_session, args, previous, out)

    players = sorted(set(result.player_track.values()))
    by_team: dict[int, list[int]] = {}
    for p in players:
        by_team.setdefault(result.team[p], []).append(p)
    crowd = _max_on_pitch(clean)
    meta = {
        "teams": [
            {"team": i, "color": team_model.names[i], "bgr": list(team_model.colors_bgr[i])}
            for i in (0, 1)
        ],
        "splits": [dataclasses.asdict(cut) for cut in splits],
        "duplicates": [dataclasses.asdict(dup) for dup in duplicates],
        "handovers": [dataclasses.asdict(h) for h in handovers],
        "junk_tracks": result.junk,
        "sideline_tracks": result.sideline,
        "links": [dataclasses.asdict(link) for link in result.links],
        "reviewed": [dataclasses.asdict(r) for r in result.reviewed],
        "identifications": [dataclasses.asdict(i) for i in out.identifications],
        "revivals_cut": out.revivals,
        "stray_rows_dropped": out.stray_rows,
        "filled_rows": out.filled_rows,
        "max_on_pitch": {str(k): v for k, v in crowd.items()},
        # Players (and their ids) carried over from this session: `pitch-eye day` uses it.
        "carried_from": prev_session.name if prev_session is not None and previous else None,
        "stitch_config": dataclasses.asdict(cfg),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    print(
        f"{len(summaries)} track ids -> {len(players)} players "
        f"({len(result.junk)} junk, {len(result.sideline)} sideline removed, "
        f"{len(splits)} ID switches cut, {len(duplicates)} duplicate boxes folded, "
        f"{len(handovers)} handovers merged, "
        f"{len(result.links)} fragments joined, {len(result.reviewed)} joins undone on review, "
        f"{out.revivals} revivals cut, "
        f"{len(out.identifications)} fixed by the player gallery)"
    )
    for team, members in sorted(by_team.items()):
        if team == NO_TEAM:
            label = "no bib"
        elif team == UNSURE_TEAM:
            label = "team still unsure"
        else:
            label = f"team {team} ({team_model.names[team]} bib)"
        print(f"  {label}: {len(members)} ids, max {crowd.get(team, 0)} on pitch at once")
    tiers: dict[str, int] = {}
    for link in result.links:
        tiers[link.tier] = tiers.get(link.tier, 0) + 1
    print("  joins by gap: " + ", ".join(f"{k} {v}" for k, v in tiers.items()))
    print(f"Saved {args.out} and {meta_path}")
    return 0


def _max_on_pitch(clean: TrackTable) -> dict[int, int]:
    """Per team, the most stitched players seen in one frame (6 bibs; keepers are no-bib)."""
    import numpy as np

    out: dict[int, int] = {}
    frame = clean["frame"].astype(np.int64)
    team = clean["team"].astype(np.int64)
    player = clean["player_track"].astype(np.int64)
    for t in np.unique(team):
        sel = team == t
        pairs = np.unique(np.column_stack([frame[sel], player[sel]]), axis=0)
        out[int(t)] = int(np.bincount(pairs[:, 0] - pairs[:, 0].min()).max())
    return out


def _clean_meta(tracks: Path) -> dict[str, Any]:
    meta_path = tracks.with_suffix(".meta.json")
    try:
        meta: dict[str, Any] = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {meta_path} (run 'pitch-eye clean' first): {exc}") from exc
    return meta


def _team_colors(meta: dict[str, Any]) -> dict[int, tuple[int, int, int]]:
    return {
        int(t["team"]): (int(t["bgr"][0]), int(t["bgr"][1]), int(t["bgr"][2]))
        for t in meta["teams"]
    }


def _cmd_analyze(args: argparse.Namespace) -> int:
    from pitch_eye.analytics.names import Names, load_names
    from pitch_eye.analytics.pdf import mmss, write_ranking_pdf
    from pitch_eye.analytics.report import TeamInfo, analyze
    from pitch_eye.tracking.table import TrackTable

    template = (
        load_calibration(args.calibration).template if args.calibration.is_file() else DEFAULT_PITCH
    )
    meta = _clean_meta(args.tracks)
    colors = _team_colors(meta)
    teams = {
        int(t["team"]): TeamInfo(f"{t['color']} bib", colors[int(t["team"])]) for t in meta["teams"]
    }
    names = load_names(args.names) if args.names.is_file() else Names()
    if not args.names.is_file():
        print(f"{args.names} not found: players are shown by id")
    table = TrackTable.read_csv(args.tracks)
    events = _video_events(args.tracks.parent)
    result = analyze(table, template, teams, args.out, names=names, events=events)
    pdf_path = args.out / "ranking.pdf"
    write_ranking_pdf(
        pdf_path,
        result.players,
        names,
        {t: info.name for t, info in teams.items()},
        colors,
        subtitle=f"Đoạn video dài {mmss(float(table['time_s'].max() - table['time_s'].min()))}",
        events=result.events,
        score=_score_line(events, names, {t: info.name for t, info in teams.items()}),
    )
    print("player".rjust(16), " team  min  dist m  m/min  max km/h   det")
    for s in result.players:
        name = names.player(s.player, s.team)[:16]
        print(
            f"{name:>16} {s.team:5d} {s.time_on_pitch_s / 60:4.1f} {s.distance_m:7.0f} "
            f"{s.meters_per_minute:6.0f} {s.top_speed_kmh:9.1f} {s.detected_share:5.0%}"
        )
    print(f"Open {args.out / 'report.html'} and {pdf_path}")
    session_root: Path | None = getattr(args, "session_root", None)
    if session_root is not None:
        day = Session(session_root).day
        if sum(s.tracks_clean.is_file() for s in day_sessions(day)) > 1:
            print(f"Day {day}: totals over its videos ...")
            _write_day(day)
    return 0


def _video_events(root: Path) -> list[Event] | None:
    """The events of the video in session folder `root`, reviewed; None before 'events'."""
    from pitch_eye.analytics.events import reviewed_events

    session = Session(root)
    if not session.events.is_file():
        print(f"{session.events} not found: no passes, shots or goals (run 'pitch-eye events')")
        return None
    return reviewed_events(session.events, session.events_review)


def _score_line(events: list[Event] | None, names: Names, labels: dict[int, str]) -> str:
    from pitch_eye.analytics.events import team_goals

    if events is None:
        return ""
    goals = team_goals(events)
    return "Tỉ số: " + " – ".join(  # noqa: RUF001 (an en dash: a score)
        f"{names.team(t, label)} {goals.get(t, 0)}" for t, label in labels.items()
    )


def _cmd_day(args: argparse.Namespace) -> int:
    day = args.day
    if day is None:
        current = current_session()
        if current is None:
            raise SessionError("No current session: pass the day (YYYYMMDD)")
        day = current.split("/")[0]
    _write_day(parse_day(day))
    return 0


def _write_day(day: str) -> None:
    """Totals of every cleaned video of a day -> outputs/<day>/analysis."""
    from pitch_eye.analytics.day import DayPart, combine_day
    from pitch_eye.analytics.events import renumber
    from pitch_eye.analytics.names import Names, load_names
    from pitch_eye.analytics.pdf import mmss, write_ranking_pdf
    from pitch_eye.analytics.report import TeamInfo, analyze
    from pitch_eye.tracking.table import TrackTable

    sessions = [s for s in day_sessions(day) if s.tracks_clean.is_file()]
    if not sessions:
        raise SessionError(f"No cleaned video on {day}: run 'pitch-eye clean' first")
    parts: list[DayPart] = []
    for s in sessions:
        meta = _clean_meta(s.tracks_clean)
        parts.append(
            DayPart(
                name=s.name,
                table=TrackTable.read_csv(s.tracks_clean),
                names=load_names(s.names) if s.names.is_file() else Names(),
                team_colors={int(t["team"]): str(t["color"]) for t in meta["teams"]},
                carried_from=meta.get("carried_from"),
            )
        )
    combined = combine_day(parts)
    per_video = [_video_events(s.root) for s in sessions]
    events: list[Event] | None = None
    if all(e is not None for e in per_video):
        events = [
            e
            for found, players, team_map, offset in zip(
                per_video,
                combined.player_of_part,
                combined.team_of_part,
                combined.offsets,
                strict=True,
            )
            for e in renumber(found or [], players, team_map, offset)
        ]
    else:
        print("Some videos have no events.csv: the day's report leaves passes and goals out")
    first = sessions[0]
    template = (
        load_calibration(first.calibration).template
        if first.calibration.is_file()
        else DEFAULT_PITCH
    )
    meta = _clean_meta(first.tracks_clean)
    colors = _team_colors(meta)
    teams = {
        int(t["team"]): TeamInfo(f"{t['color']} bib", colors[int(t["team"])]) for t in meta["teams"]
    }
    out = sessions[0].root.parent / "analysis"
    result = analyze(combined.table, template, teams, out, names=combined.names, events=events)
    pdf_path = out / "ranking.pdf"
    lengths = zip(sessions, combined.seconds, strict=True)
    videos = ", ".join(f"{s.root.name} ({mmss(length)})" for s, length in lengths)
    write_ranking_pdf(
        pdf_path,
        result.players,
        combined.names,
        {t: info.name for t, info in teams.items()},
        colors,
        title=f"Thống kê ngày {day[6:]}/{day[4:6]}/{day[:4]}",
        subtitle=f"{len(sessions)} video, tổng {mmss(sum(combined.seconds))}: {videos}",
        events=result.events,
        score=_score_line(events, combined.names, {t: info.name for t, info in teams.items()}),
    )
    print(f"Day {day}: {len(sessions)} videos, {len(result.players)} players")
    print("player".rjust(16), " team  min  dist m  m/min  max km/h")
    for st in result.players:
        name = combined.names.player(st.player, st.team)[:16]
        print(
            f"{name:>16} {st.team:5d} {st.time_on_pitch_s / 60:4.1f} {st.distance_m:7.0f} "
            f"{st.meters_per_minute:6.0f} {st.top_speed_kmh:9.1f}"
        )
    print(f"Open {out / 'report.html'} and {pdf_path}")


def _cmd_render(args: argparse.Namespace) -> int:
    from pitch_eye.tracking.table import TrackTable
    from pitch_eye.viz.render import render_video, team_marks_factory

    calib = load_calibration(args.calibration)
    table = TrackTable.read_csv(args.tracks)
    team_colors = _team_colors(_clean_meta(args.tracks))
    ball_path = args.tracks.parent / "ball.csv"
    ball = TrackTable.read_csv(ball_path) if ball_path.is_file() else None
    if ball is not None:
        print(f"Drawing the ball from {ball_path}")
    t0 = time.perf_counter()
    n = render_video(
        args.video,
        table,
        calib.template,
        args.out,
        team_marks_factory(team_colors),
        ball=ball,
    )
    print(f"Rendered {n} frames in {time.perf_counter() - t0:.0f}s -> {args.out}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pitch-eye")
    sub = parser.add_subparsers(dest="command", required=True)
    with_session = argparse.ArgumentParser(add_help=False)
    with_session.add_argument(
        "-s",
        "--session",
        help="Session DAY/VIDEO under outputs/, e.g. 20261011/GX043492 (the video name "
        "alone if unique; default: from the video, else the one used last; see "
        "'pitch-eye sessions')",
    )
    with_session.add_argument(
        "--date",
        help="Match day YYYYMMDD of a new video (needed when the camera clock was not set)",
    )

    p_info = sub.add_parser("info", help="Show video metadata")
    p_info.add_argument("video", type=Path)
    p_info.set_defaults(func=_cmd_info)

    p_ext = sub.add_parser("extract-frames", help="Save frames as images", parents=[with_session])
    p_ext.add_argument("video", type=Path)
    p_ext.add_argument("-o", "--out", type=Path)
    p_ext.add_argument("--every", type=float, default=1.0, help="Seconds between frames")
    p_ext.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p_ext.add_argument("--end", type=float, default=None, help="End time (s)")
    p_ext.set_defaults(func=_cmd_extract)

    p_cal = sub.add_parser(
        "calibrate", help="Click pitch landmarks to calibrate the camera", parents=[with_session]
    )
    p_cal.add_argument("video", type=Path)
    p_cal.add_argument("-o", "--out", type=Path)
    p_cal.add_argument("--at", type=float, default=0.0, help="Time (s) of the frame to use")
    _add_pitch_args(
        p_cal,
        fallback=f"the --resume file if any, else the default {_describe_pitch(DEFAULT_PITCH)}",
    )
    p_cal.add_argument("--resume", action="store_true", help="Start from the clicks saved in --out")
    p_cal.add_argument(
        "--fresh", action="store_true", help="Ignore autosaved/saved clicks and start over"
    )
    p_cal.add_argument("--display-width", type=int, default=1600)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_refit = sub.add_parser(
        "refit", help="Re-fit a calibration file from its stored clicks", parents=[with_session]
    )
    p_refit.add_argument("calibration", type=Path, nargs="?")
    p_refit.add_argument("--video", type=Path, default=None, help="Write preview images")
    p_refit.add_argument("--at", type=float, default=None)
    _add_pitch_args(p_refit, fallback="the value stored in the calibration file")
    p_refit.set_defaults(func=_cmd_refit)

    p_det = sub.add_parser(
        "detect", help="Run YOLO on the video, save on-pitch detections", parents=[with_session]
    )
    p_det.add_argument("video", type=Path)
    p_det.add_argument("--calibration", type=Path)
    p_det.add_argument("--weights", type=Path, default=Path("weights/yolo26m.pt"))
    p_det.add_argument("-o", "--out", type=Path)
    p_det.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p_det.add_argument("--end", type=float, default=None, help="End time (s)")
    p_det.add_argument("--stride", type=int, default=1, help="Process every N-th frame")
    p_det.add_argument("--imgsz", type=int, default=1920, help="YOLO inference size")
    p_det.add_argument("--conf", type=float, default=0.1, help="Min detection confidence")
    p_det.set_defaults(func=_cmd_detect)

    p_ball = sub.add_parser(
        "detect-ball",
        help="Run YOLO for the ball only, save every candidate on the pitch",
        parents=[with_session],
    )
    p_ball.add_argument("video", type=Path, nargs="?")
    p_ball.add_argument("--calibration", type=Path)
    p_ball.add_argument("--weights", type=Path, default=Path("weights/yolo26m.pt"))
    p_ball.add_argument("-o", "--out", type=Path)
    p_ball.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p_ball.add_argument("--end", type=float, default=None, help="End time (s)")
    p_ball.add_argument("--stride", type=int, default=1, help="Process every N-th frame")
    p_ball.add_argument("--imgsz", type=int, default=1920, help="YOLO inference size")
    p_ball.add_argument(
        "--conf", type=float, default=0.05, help="Min confidence (low: tracking decides)"
    )
    p_ball.set_defaults(func=_cmd_detect_ball)

    p_pose = sub.add_parser(
        "pose",
        help="YOLO-pose skeletons of the players near the ball (for touches in 'events')",
        parents=[with_session],
    )
    p_pose.add_argument("video", type=Path, nargs="?")
    p_pose.add_argument("--calibration", type=Path)
    p_pose.add_argument("--balls", type=Path, help="Ball candidates (detect-ball)")
    p_pose.add_argument("--detections", type=Path, help="People (detect)")
    p_pose.add_argument("--tracks", type=Path, help="Cleaned tracks (clean)")
    p_pose.add_argument("--weights", type=Path, default=Path("weights/yolo26m-pose.pt"))
    p_pose.add_argument("-o", "--out", type=Path)
    p_pose.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p_pose.add_argument("--end", type=float, default=None, help="End time (s)")
    p_pose.add_argument("--imgsz", type=int, default=320, help="Pose inference size per crop")
    p_pose.add_argument("--near", type=float, default=5.0, help="Players this near the ball (m)")
    p_pose.set_defaults(func=_cmd_pose)

    p_evt = sub.add_parser(
        "events",
        help="Ball path, then passes, shots, goals, assists and tackles from it",
        parents=[with_session],
    )
    p_evt.add_argument("--calibration", type=Path)
    p_evt.add_argument("--balls", type=Path, help="Ball candidates (detect-ball)")
    p_evt.add_argument("--detections", type=Path, help="People (detect)")
    p_evt.add_argument("--tracks", type=Path, help="Cleaned tracks (clean)")
    p_evt.add_argument("--poses", type=Path, help="Skeletons (pose), used if present")
    p_evt.add_argument("--ball-out", type=Path)
    p_evt.add_argument("-o", "--out", type=Path)
    p_evt.set_defaults(func=_cmd_events)

    p_trk = sub.add_parser(
        "track",
        help="Track saved detections (seconds), export pitch positions",
        parents=[with_session],
    )
    p_trk.add_argument("detections", type=Path, nargs="?")
    p_trk.add_argument("--calibration", type=Path)
    p_trk.add_argument("-o", "--out", type=Path)
    p_trk.add_argument(
        "--no-teams", action="store_true", help="Plain ByteTrack (tracks may jump between teams)"
    )
    p_trk.set_defaults(func=_cmd_track)

    p_cln = sub.add_parser(
        "clean", help="Split teams by bib color, drop junk, join fragments", parents=[with_session]
    )
    p_cln.add_argument("tracks", type=Path, nargs="?")
    p_cln.add_argument("-o", "--out", type=Path)
    p_cln.add_argument(
        "--video",
        type=Path,
        help="Source video: compare player appearance to join long gaps safely",
    )
    p_cln.add_argument(
        "--calibration",
        type=Path,
        help="Pitch size for the sideline check",
    )
    p_cln.add_argument(
        "--no-subs-before",
        type=float,
        metavar="SECONDS",
        help="No substitute came on before this time: every player seen earlier is one "
        "of those already playing (e.g. 123 for a first substitution at 2:03)",
    )
    p_cln.add_argument(
        "--sub",
        type=_substitution,
        action="append",
        default=[],
        metavar="TEAM@TIME[=ID]",
        help="A substitution: bib team (0 / 1, as `clean` prints them) and time in the "
        "video (seconds or m:ss), e.g. 0@2:06; =ID when the player coming on played "
        "earlier that day (keeps their id, e.g. 0@3:32=254). Repeat for each. The roster "
        "is then known for the whole video: every piece is one of the players on the "
        "pitch at the time",
    )
    p_cln.add_argument(
        "--after",
        metavar="DAY/VIDEO",
        help="Session of the previous video of the same match (default: the previous "
        "GoPro chapter, e.g. GX013494 before GX023494): its players start this one and "
        "keep their ids and names. Needs --no-subs-before or --sub",
    )
    p_cln.add_argument(
        "--no-after", action="store_true", help="Do not carry players over from a previous video"
    )
    p_cln.add_argument(
        "--no-fill",
        action="store_true",
        help="Do not add positions for players on the pitch while they are not detected",
    )
    p_cln.add_argument(
        "--no-smooth",
        action="store_true",
        help="Keep the raw foot-point positions (they jitter, most at the far sideline)",
    )
    p_cln.set_defaults(func=_cmd_clean)

    p_rnd = sub.add_parser(
        "render",
        help="Draw cleaned tracks (team colors) onto the video",
        parents=[with_session],
    )
    p_rnd.add_argument("video", type=Path, nargs="?", help="Default: the session's video")
    p_rnd.add_argument("--tracks", type=Path)
    p_rnd.add_argument("--calibration", type=Path)
    p_rnd.add_argument("-o", "--out", type=Path)
    p_rnd.set_defaults(func=_cmd_render)

    p_ana = sub.add_parser(
        "analyze",
        help="Distance, speed, heatmaps and team shape from cleaned tracks",
        parents=[with_session],
    )
    p_ana.add_argument("tracks", type=Path, nargs="?")
    p_ana.add_argument("--calibration", type=Path)
    p_ana.add_argument("-o", "--out", type=Path)
    p_ana.add_argument(
        "--names",
        type=Path,
        help='Player / team names: {"teams": {"0": "Đỏ"}, "players": {"3": "..."}} '
        "(real names: keep it out of git)",
    )
    p_ana.set_defaults(func=_cmd_analyze)

    p_day = sub.add_parser(
        "day",
        help="Totals of every cleaned video of a day -> outputs/<day>/analysis "
        "(also run by 'analyze' once a day has two videos)",
    )
    p_day.add_argument("day", nargs="?", help="YYYYMMDD (default: the current session's day)")
    p_day.set_defaults(func=_cmd_day)

    p_ses = sub.add_parser("sessions", help="List the videos' output folders and their steps")
    p_ses.set_defaults(func=_cmd_sessions)
    return parser


_SESSION_PATHS: dict[str, dict[str, str]] = {
    # command -> {argument: Session attribute} filled when the argument is not given
    "extract-frames": {"out": "frames"},
    "calibrate": {"out": "calibration"},
    "refit": {"calibration": "calibration"},
    "detect": {"calibration": "calibration", "out": "detections"},
    "detect-ball": {"calibration": "calibration", "out": "balls", "video": "video"},
    "track": {"detections": "detections", "calibration": "calibration", "out": "tracks"},
    "pose": {
        "video": "video",
        "calibration": "calibration",
        "balls": "balls",
        "detections": "detections",
        "tracks": "tracks_clean",
        "out": "poses",
    },
    "events": {
        "calibration": "calibration",
        "balls": "balls",
        "detections": "detections",
        "tracks": "tracks_clean",
        "poses": "poses",
        "ball_out": "ball",
        "out": "events",
    },
    "clean": {
        "tracks": "tracks",
        "out": "tracks_clean",
        "calibration": "calibration",
        "video": "video",
    },
    "render": {
        "video": "video",
        "tracks": "tracks_clean",
        "calibration": "calibration",
        "out": "video_out",
    },
    "analyze": {
        "tracks": "tracks_clean",
        "calibration": "calibration",
        "out": "analysis",
        "names": "names",
    },
}


def _apply_session(args: argparse.Namespace) -> None:
    """Fill the paths not given on the command line from the session's folder."""
    defaults = _SESSION_PATHS.get(args.command)
    if defaults is None:
        return
    missing = [arg for arg in defaults if getattr(args, arg, None) is None]
    optional = {"clean": {"video"}, "pose": {"video"}, "events": {"poses"}}.get(args.command, set())
    if not set(missing) - optional and args.session is None:
        return  # every path given: no session needed
    video = getattr(args, "video", None)
    session = resolve_session(args.session, video, getattr(args, "date", None))
    print(f"Session: {session.name} ({session.root})")
    if video is not None and args.command in ("calibrate", "detect"):
        session.remember_video(video)
    for arg, attr in defaults.items():
        if getattr(args, arg, None) is None:
            setattr(args, arg, getattr(session, attr))
    if args.command == "render" and args.video is None:
        raise SessionError(f"No video recorded for session {session.name}: pass the video path")
    if args.command in ("clean", "analyze"):
        args.session_root = session.root


def _cmd_sessions(args: argparse.Namespace) -> int:
    sessions = list_sessions()
    if not sessions:
        print("No sessions yet: start with 'pitch-eye calibrate <video> --date YYYYMMDD'")
        return 0
    current = current_session()
    for s in sessions:
        mark = "*" if s.name == current else " "
        video = s.video.name if s.video is not None else "-"
        print(f"{mark} {s.name:28} video {video:20} done: {', '.join(s.steps_done()) or '-'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        _apply_session(args)
        code: int = args.func(args)
    except (VideoOpenError, CalibrationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
