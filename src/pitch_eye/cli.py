"""Command-line entry point: `pitch-eye <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pitch_eye.ingest import VideoOpenError, extract_frames, probe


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except (VideoOpenError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
