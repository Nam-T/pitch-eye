# pitch-eye

English | [Tiếng Việt](README.vi.md)

Player tracking and performance analytics for amateur football, from a single fixed camera (GoPro HERO7 Black) mounted high above the pitch.

## Demo
![pitch-eye demo: boxes coloured by team, stable player IDs, top-down pitch map in the top-left corner](docs/media/demo.gif)

A 10-second excerpt of a 7-a-side match recorded on 11 October 2026. Boxes are coloured by team and goalkeepers are drawn in white. Each player keeps one ID for the whole match. The map in the top-left corner shows positions on the pitch in metres; hollow dots are positions inferred while the camera cannot see the player. Full video (2 min 8 s, 720p): [docs/media/demo.mp4](docs/media/demo.mp4). Published with the consent of the recording's owner; player names are not stored in this repository.

## Features
- Fisheye correction and homography: image coordinates to pitch coordinates (metres)
- Player and ball detection and tracking (YOLO + ByteTrack)
- Team assignment from bib colour
- Analytics: heatmaps, distance covered, speed, team shape

## Pipeline
```mermaid
flowchart LR
  A[GoPro 7 video] --> B[Fisheye correction]
  B --> C[Homography to 2D pitch]
  C --> D[Player/ball detection]
  D --> E[Tracking + IDs]
  E --> F[Heatmaps, speed, team shape]
  E --> G[Passes, shots, goals, tackles]
```

## Getting started
```bash
uv sync
uv run pitch-eye info path/to/video.MP4
uv run pitch-eye calibrate path/to/video.MP4 --at 10 --date 20261011  # opens session outputs/<date>/<video>/, see docs/en/calibration.md
uv run pitch-eye detect path/to/video.MP4                    # YOLO -> outputs/<date>/<video>/detections.npz
uv run pitch-eye track                                       # team-aware tracking -> tracks.csv
uv run pitch-eye clean                                       # join fragments into players, see docs/en/stitching.md
uv run pitch-eye detect-ball                                 # ball candidates -> balls.npz
uv run pitch-eye pose                                        # skeletons near the ball (touches) -> poses.npz
uv run pitch-eye events                                      # ball path; passes, shots, goals, tackles, see docs/en/analytics.md
uv run pitch-eye render                                      # draw the results on the video
uv run pitch-eye analyze                                     # distance, speed, heatmaps, PDF ranking
uv run pitch-eye day 20261117                                # day totals over its videos (also after analyze)
uv run pitch-eye sessions                                    # processed videos and the steps already run
```

Each video gets its own folder, `outputs/<date>/<video>/` (a *session*, named `YYYYMMDD/<video>`), so one match day can hold several videos. The match date comes from `--date YYYYMMDD` when a session is created (the first command run on that video). If the GoPro clock is set correctly, the date is read from the MP4 file instead; the sample video reports 2016-01-01 because the clock was never set, so it needs `--date`. Afterwards, any command given the video finds its session by file name. Other commands use the most recent session, or the one passed with `-s 20261011/GX043492` (or just `-s GX043492` if only one day has a video with that name). The video path is stored in the session, so `clean` and `render` do not need it again. Player names go in `outputs/<date>/<video>/names.json` (see docs/en/analytics.md).

If the camera stands **in exactly the same place** as before, the previous calibration can be reused: `pitch-eye detect <new video> --calibration outputs/<date>/<old video>/calibration.json`. If the camera has moved, run `calibrate` again.

YOLO weights are expected at `weights/yolo26m.pt` (download from Ultralytics).

## Documentation
- [Calibration: clicking pitch landmarks](docs/en/calibration.md)
- [Tracking and stitching](docs/en/stitching.md)
- [Analytics: distance, speed, heatmaps, PDF](docs/en/analytics.md)

## Project layout (`src/pitch_eye/`)
```
ingest/        # video reading, frame extraction, lens correction
calibration/   # pitch homography
detection/     # player and ball detection
tracking/      # ID assignment
analytics/     # metrics, heatmaps
viz/           # rendering, dashboard
```

## References
- [roboflow/sports](https://github.com/roboflow/sports)
- [SoccerTrack](https://github.com/AtomScott/SoccerTrack)
- [floodlight](https://github.com/floodlight-sports/floodlight)
- [mplsoccer](https://github.com/andrewRowlinson/mplsoccer)
