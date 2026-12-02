"""Recording date stored in an MP4 file by the camera (`moov/mvhd` creation time).

Only as good as the camera's clock: the sample GoPro had never been set and wrote
2016-01-01. `recording_date` therefore returns None for dates that cannot be a real
recording (before `MIN_YEAR` or in the future), and the caller asks for the date.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

MIN_YEAR = 2018  # older dates are an unset camera clock (GoPro default: 2016-01-01)
_MP4_EPOCH = datetime(1904, 1, 1)


def _boxes(f: BinaryIO, start: int, end: int) -> Iterator[tuple[str, int, int]]:
    """(type, payload start, box end) of the boxes between `start` and `end`."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, kind = struct.unpack(">I4s", f.read(8))
        header = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header:
            return  # corrupt box: stop rather than loop
        yield kind.decode("latin-1"), pos + header, pos + size
        pos += size


def mp4_creation_time(path: Path) -> datetime | None:
    """Creation time from `moov/mvhd`, as the camera wrote it; None if missing."""
    try:
        with path.open("rb") as f:
            end = path.stat().st_size
            for kind, start, stop in _boxes(f, 0, end):
                if kind != "moov":
                    continue
                for inner, payload, _ in _boxes(f, start, stop):
                    if inner != "mvhd":
                        continue
                    f.seek(payload)
                    version = f.read(4)[0]
                    raw = f.read(8 if version == 1 else 4)
                    seconds = struct.unpack(">Q" if version == 1 else ">I", raw)[0]
                    return _MP4_EPOCH + timedelta(seconds=seconds)
    except (OSError, struct.error, IndexError):
        return None
    return None


def recording_date(path: Path, today: date | None = None) -> date | None:
    """The day the video was recorded, if the camera's clock looks set."""
    created = mp4_creation_time(path)
    if created is None:
        return None
    day = created.date()
    if day.year < MIN_YEAR or day > (today or date.today()):
        return None
    return day
