"""Command-line entry point: `pitch-eye <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from pitch_eye.calibration import (
    Calibration,
    CalibrationError,
    Observations,
    PitchTemplate,
    draw_overlay,
    fit_camera_model,
    load_calibration,
    pitch_mask,
    save_calibration,
    top_down_view,
)
from pitch_eye.ingest import VideoOpenError, extract_frames, iter_frames, probe
from pitch_eye.ingest.video import BGRImage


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


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from pitch_eye.calibration.ui import CalibrationSession, run_calibration_ui

    template = PitchTemplate(args.length, args.width, args.goal_width)
    observations = Observations()
    if args.resume and args.out.is_file():
        previous = load_calibration(args.out)
        if previous.template != template:
            print(f"warning: pitch size differs from {args.out}; keeping only valid clicks")
        observations = previous.observations
        observations.points = {
            k: v for k, v in observations.points.items() if k in template.keypoints()
        }
        observations.lines = {k: v for k, v in observations.lines.items() if k in template.lines()}

    image = _read_frame_at(args.video, args.at)
    session = run_calibration_ui(
        CalibrationSession(image=image, template=template, observations=observations),
        display_width=args.display_width,
    )
    if session is None or session.model is None:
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
    print(f"Saved {args.out}")
    for p in previews:
        print(f"  preview: {p}")
    return 0


def _cmd_refit(args: argparse.Namespace) -> int:
    """Re-run the fit from the clicks stored in a calibration file (no GUI)."""
    previous = load_calibration(args.calibration)
    h, w = previous.model.image_height, previous.model.image_width
    model, report = fit_camera_model(previous.observations, previous.template, (w, h))
    calib = Calibration(
        model,
        previous.template,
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
    p_cal.add_argument("--length", type=float, default=50.0, help="Pitch length (m)")
    p_cal.add_argument("--width", type=float, default=30.0, help="Pitch width (m)")
    p_cal.add_argument("--goal-width", type=float, default=None, help="Goal width (m)")
    p_cal.add_argument("--resume", action="store_true", help="Start from clicks in --out")
    p_cal.add_argument("--display-width", type=int, default=1600)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_refit = sub.add_parser("refit", help="Re-fit a calibration file from its stored clicks")
    p_refit.add_argument("calibration", type=Path)
    p_refit.add_argument("--video", type=Path, default=None, help="Write preview images")
    p_refit.add_argument("--at", type=float, default=None)
    p_refit.set_defaults(func=_cmd_refit)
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
