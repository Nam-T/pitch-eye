# Analytics

English | [Tiếng Việt](../vi/analytics.md)

`pitch-eye analyze` reads the session's `tracks_clean.csv` (produced by `clean`) in `outputs/<date>/<video>/` and writes its results to `analysis/` in the same session:

```bash
uv run pitch-eye analyze                     # latest session; -s 20261011/GX043492 to pick another
open outputs/<date>/<video>/analysis/report.html   # report: player table, heatmaps, team shape
open outputs/<date>/<video>/analysis/ranking.pdf   # printable ranking
```

## Player names (`--names`, default `names.json` in the session)
After `clean`, IDs are numbers. Whoever reviews the match assigns names in a JSON file that is **never committed** (these are real people; `outputs/` is gitignored):

```json
{"teams": {"0": "Đỏ", "1": "Vàng"}, "players": {"1": "...", "3": "..."}}
```

Team names belong here because the camera reads bib colour under the pitch lighting: the red bibs in the sample video come out as "orange". IDs without a name keep their number (`#7`); an unnamed goalkeeper is shown as `#9 (thủ môn)` ("goalkeeper"). IDs change whenever `clean` is re-run with different rules, so check the names file after every such run.

```mermaid
flowchart LR
    A[tracks_clean.csv<br/>smoothed positions, speed_mps, filled] --> B[stats.py<br/>distance, speed, speed zones]
    A --> C[heatmap.py<br/>seconds per 0.5m cell]
    A --> D[shape.py<br/>average positions, team length/width]
    B & C & D --> E[report.py<br/>players.csv, analysis.json, team_shape.csv, PNG, report.html]
```

| File | Contents |
|---|---|
| `players.csv` | per player: time on the pitch, distance, m/min, top speed, distance per speed zone, number of high-speed runs / sprints, share of frames detected, share of distance inferred |
| `analysis.json` | the above + team shape (medians) + the configuration used |
| `team_shape.csv` | per second and team: centroid, length and width of the team shape |
| `heatmaps/player_<id>.png`, `heatmaps/team_<n>.png` | heatmaps |
| `positions_team_<n>.png` | average positions (with movement spread) |
| `report.html` | everything in one page, **kept locally only** (real people's data, never published) |
| `ranking.pdf` | one A4 page: ranking by distance, and by high-speed distance (>= 19.8 km/h, with number of runs and top speed). Every table includes minutes played (min:sec), so a substitute's few seconds are not read as a poor performance. Requires a TrueType font with Vietnamese glyphs (Arial / DejaVu Sans, see `pdf.py`) |

## Day totals (`pitch-eye day`, `day.py`)
A day can hold several videos (`outputs/<date>/<video>/`): GoPro chapters of one recording and separate recordings. Once a day has two cleaned videos, every `analyze` also writes the day's totals to `outputs/<date>/analysis/` (same files: `players.csv`, `report.html`, `ranking.pdf`, heatmaps); `uv run pitch-eye day 20261117` writes them on demand.

```mermaid
flowchart LR
  A[GX013494 tracks_clean + names] --> C[one table on one clock<br/>1s gap between videos]
  B[GX023494 tracks_clean + names] --> C
  C --> D[analyze: same metrics] --> E[outputs/date/analysis]
```

- Videos are in playing order: GoPro files by recording, then chapter (GX013494, GX023494, GX013495); others after them by name.
- One person, one row: the same name in several videos, or an id carried over from the previous chapter (`clean` records `carried_from`). An unnamed id of an unrelated video stays separate (it gets a fresh id if the number is taken): ids of different recordings mean nothing together.
- Teams are numbered as in the first video, matched by bib colour.
- Distance and minutes are sums over the videos, top speed the best of them; nothing runs across the gap between two videos. 20261117: totals equal the sum of the two videos for all 16 players.

## Metrics (`stats.py`)
- **Time on the pitch**: sum of consecutive steps (rows at most 0.2s apart). Filled frames (`filled` > 0) count: the player is still playing.
- **Distance**: length of the smoothed path. The part covered during frames without a detection is reported separately (`inferred_distance_m`). An inferred path is shorter than the real one, so distance is **under**-counted, never over-counted.
- **Speed zones** (thresholds common in football tracking): walking < 7.2 km/h, jogging < 14.4, running < 19.8, high speed < 25.2, sprinting from 25.2 km/h. A high-speed run / sprint must stay above the threshold for >= 1s.
- **Top speed**: best distance over **1 second**, divided by 1s, only on windows with >= 80% of frames detected. Per-frame instantaneous speed is not usable: in the sample video, player 1's instantaneous peak of 31 km/h is a spike caused by the box being cut by the image edge, while the 2 seconds around it cover only 6.7m. The 1-second measure gives 11–25 km/h, consistent with the runs visible in the video (players 8 and 11 cover 12–13m in 2s → 23–25 km/h).
- "Unsure" tracks (`team = -3`, a box around two people) get no statistics.

## Team shape (`shape.py`)
Only the 6 bib-wearing players of each team are used. Goalkeepers wear no bib, so their team is not known yet. Only frames with **exactly 6** players of the team on the map are used: frames with 7 during a substitution are dropped. Length and width are measured between the 2nd and 5th player (along each axis), so one player pushing high or dropping deep does not stretch the whole shape. Average positions are drawn only for players with >= 30s on the pitch: a late substitute's few seconds say nothing about position.

## Sample video (2 minutes)
Outfield players who played the full 2 minutes: 151–239m, i.e. 70–112 m/min. Goalkeepers: 79–95m. Top speed 13–25 km/h. Detected share 62–100%: the lowest is red player 1 (62%), who often runs into the blind spot below the camera.

## Limitations
- Possession is not known yet: team shape is not split into attacking / defending phases.
- Goalkeepers are not assigned to a team yet (this needs to know which team defends which goal, and whether teams switch ends at half time).
- In a 90-minute video with a change of ends at half time, heatmaps and average positions should be split by half.
