"""Command-line entry point: `pitch-eye <command>`."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from pitch_eye.detection.detections import FloatArray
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


def _cmd_detect(args: argparse.Namespace) -> int:
    from pitch_eye.detection.detector import PlayerDetector
    from pitch_eye.tracking.pipeline import detect_video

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


def _cmd_clean(args: argparse.Namespace) -> int:
    import numpy as np

    from pitch_eye.calibration.pitch import DEFAULT_PITCH
    from pitch_eye.tracking.appearance import sample_rows, track_appearance
    from pitch_eye.tracking.duplicates import (
        find_duplicates,
        find_handovers,
        fold_duplicates,
        merge_handovers,
    )
    from pitch_eye.tracking.split import confirm_teams, split_tracks, trim_stray_ends
    from pitch_eye.tracking.stitch import StitchConfig, stitch_tracks
    from pitch_eye.tracking.table import TrackTable, summarize_tracks
    from pitch_eye.tracking.teams import NO_TEAM, UNSURE_TEAM, classify_teams

    pitch = load_calibration(args.calibration).template if args.calibration.is_file() else None
    if pitch is None:
        print(f"{args.calibration} not found: using default pitch {DEFAULT_PITCH}")
    pitch = pitch or DEFAULT_PITCH
    raw, stray = trim_stray_ends(TrackTable.read_csv(args.tracks))
    if stray:
        print(f"  dropped {stray} stray rows (a lost track revived for a frame or two)")
    _, first_model = classify_teams(summarize_tracks(raw, pitch))
    table, splits = split_tracks(raw, first_model)
    table = table.with_columns(source_track=raw["track_id"])
    for cut in splits:
        print(
            f"  cut track {cut.track_id} at {cut.time_s:.1f}s (bib changed "
            f"{cut.team_before} -> {cut.team_after}): rest is track {cut.new_track_id}"
        )
    summaries = summarize_tracks(table, pitch)
    teams, team_model = classify_teams(summaries)  # again, on tracks that are now pure
    teams = confirm_teams(table, team_model, teams)  # weak evidence: decided by the chain
    unsure = sorted(t for t, team in teams.items() if team == UNSURE_TEAM)
    if unsure:
        print(f"  team unsure (too few clear frames), decided by stitching: {unsure}")
    duplicates = find_duplicates(table, summaries, teams)
    for dup in duplicates:
        print(
            f"  track {dup.track_id} is a second box on track {dup.host_track}'s player "
            f"({dup.distance_m:.1f}m apart, together in {dup.shared_frames:.0%} of frames)"
        )
    if duplicates:
        table = fold_duplicates(table, duplicates)
        summaries = summarize_tracks(table, pitch)
        teams = {tid: teams[tid] for tid in summaries}  # hosts keep their team
    handovers = find_handovers(table, summaries, teams)
    for h in handovers:
        print(
            f"  track {h.track_id} took over track {h.original_track}'s player "
            f"({h.overlap_s:.1f}s together, {h.distance_m:.2f}m apart, "
            f"box overlap {h.iou:.2f}): back to {h.original_track}"
        )
    if handovers:
        table = merge_handovers(table, handovers)
        summaries = summarize_tracks(table, pitch)
        teams = {tid: teams[tid] for tid in summaries}
    appearance: dict[int, FloatArray] = {}
    if args.video is None:
        print("No --video: appearance is unknown, only short gaps (<= 3s) are joined")
    else:
        print(f"Reading player appearance from {args.video} ...", flush=True)
        appearance = track_appearance(table, sample_rows(args.video, table))
        print(f"  appearance for {len(appearance)}/{len(summaries)} tracks")
    cfg = StitchConfig(pitch=pitch)
    result = stitch_tracks(summaries, teams, cfg, appearance)

    ids = table["track_id"].astype(np.int64)
    keep = np.isin(ids, list(result.player_track))
    clean = table.filter(keep)
    clean_ids = clean["track_id"].astype(np.int64)
    clean = clean.with_columns(
        team=np.array(
            [result.team[result.player_track[int(t)]] for t in clean_ids], dtype=np.float64
        ),
        player_track=np.array([result.player_track[int(t)] for t in clean_ids], dtype=np.float64),
    )
    clean.write_csv(args.out)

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
        "max_on_pitch": {str(k): v for k, v in crowd.items()},
        "stitch_config": dataclasses.asdict(cfg),
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    print(
        f"{len(summaries)} track ids -> {len(players)} players "
        f"({len(result.junk)} junk, {len(result.sideline)} sideline removed, "
        f"{len(splits)} ID switches cut, {len(duplicates)} duplicate boxes folded, "
        f"{len(handovers)} handovers merged, "
        f"{len(result.links)} fragments joined)"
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


def _cmd_render(args: argparse.Namespace) -> int:
    from pitch_eye.tracking.table import TrackTable
    from pitch_eye.viz.render import render_video, team_marks_factory

    calib = load_calibration(args.calibration)
    table = TrackTable.read_csv(args.tracks)
    meta_path = args.tracks.with_suffix(".meta.json")
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {meta_path} (run 'pitch-eye clean' first): {exc}") from exc
    team_colors = {
        int(t["team"]): (int(t["bgr"][0]), int(t["bgr"][1]), int(t["bgr"][2]))
        for t in meta["teams"]
    }
    t0 = time.perf_counter()
    n = render_video(args.video, table, calib.template, args.out, team_marks_factory(team_colors))
    print(f"Rendered {n} frames in {time.perf_counter() - t0:.0f}s -> {args.out}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pitch-eye")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show video metadata")
    p_info.add_argument("video", type=Path)
    p_info.set_defaults(func=_cmd_info)

    p_ext = sub.add_parser("extract-frames", help="Save frames as images")
    p_ext.add_argument("video", type=Path)
    p_ext.add_argument("-o", "--out", type=Path, default=Path("outputs/frames"))
    p_ext.add_argument("--every", type=float, default=1.0, help="Seconds between frames")
    p_ext.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p_ext.add_argument("--end", type=float, default=None, help="End time (s)")
    p_ext.set_defaults(func=_cmd_extract)

    p_cal = sub.add_parser("calibrate", help="Click pitch landmarks to calibrate the camera")
    p_cal.add_argument("video", type=Path)
    p_cal.add_argument("-o", "--out", type=Path, default=Path("outputs/calibration.json"))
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

    p_refit = sub.add_parser("refit", help="Re-fit a calibration file from its stored clicks")
    p_refit.add_argument("calibration", type=Path)
    p_refit.add_argument("--video", type=Path, default=None, help="Write preview images")
    p_refit.add_argument("--at", type=float, default=None)
    _add_pitch_args(p_refit, fallback="the value stored in the calibration file")
    p_refit.set_defaults(func=_cmd_refit)

    p_det = sub.add_parser("detect", help="Run YOLO on the video, save on-pitch detections")
    p_det.add_argument("video", type=Path)
    p_det.add_argument("--calibration", type=Path, default=Path("outputs/calibration.json"))
    p_det.add_argument("--weights", type=Path, default=Path("weights/yolo26m.pt"))
    p_det.add_argument("-o", "--out", type=Path, default=Path("outputs/detections.npz"))
    p_det.add_argument("--start", type=float, default=0.0, help="Start time (s)")
    p_det.add_argument("--end", type=float, default=None, help="End time (s)")
    p_det.add_argument("--stride", type=int, default=1, help="Process every N-th frame")
    p_det.add_argument("--imgsz", type=int, default=1920, help="YOLO inference size")
    p_det.add_argument("--conf", type=float, default=0.1, help="Min detection confidence")
    p_det.set_defaults(func=_cmd_detect)

    p_trk = sub.add_parser("track", help="Track saved detections (seconds), export pitch positions")
    p_trk.add_argument("detections", type=Path, nargs="?", default=Path("outputs/detections.npz"))
    p_trk.add_argument("--calibration", type=Path, default=Path("outputs/calibration.json"))
    p_trk.add_argument("-o", "--out", type=Path, default=Path("outputs/tracks.csv"))
    p_trk.add_argument(
        "--no-teams", action="store_true", help="Plain ByteTrack (tracks may jump between teams)"
    )
    p_trk.set_defaults(func=_cmd_track)

    p_cln = sub.add_parser("clean", help="Split teams by bib color, drop junk, join fragments")
    p_cln.add_argument("tracks", type=Path, nargs="?", default=Path("outputs/tracks.csv"))
    p_cln.add_argument("-o", "--out", type=Path, default=Path("outputs/tracks_clean.csv"))
    p_cln.add_argument(
        "--video",
        type=Path,
        help="Source video: compare player appearance to join long gaps safely",
    )
    p_cln.add_argument(
        "--calibration",
        type=Path,
        default=Path("outputs/calibration.json"),
        help="Pitch size for the sideline check",
    )
    p_cln.set_defaults(func=_cmd_clean)

    p_rnd = sub.add_parser("render", help="Draw cleaned tracks (team colors) onto the video")
    p_rnd.add_argument("video", type=Path)
    p_rnd.add_argument("--tracks", type=Path, default=Path("outputs/tracks_clean.csv"))
    p_rnd.add_argument("--calibration", type=Path, default=Path("outputs/calibration.json"))
    p_rnd.add_argument("-o", "--out", type=Path, default=Path("outputs/tracks_clean.mp4"))
    p_rnd.set_defaults(func=_cmd_render)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except (VideoOpenError, CalibrationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
