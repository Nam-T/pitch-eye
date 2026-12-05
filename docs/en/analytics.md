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

## Ball and match events (`detect-ball`, `pose`, `events`)

```bash
uv run pitch-eye detect-ball        # YOLO "sports ball" boxes, low confidence (~35 min / 9 min video) -> balls.npz
uv run pitch-eye pose               # skeletons of the players near the ball (~7 min / 9 min video) -> poses.npz
uv run pitch-eye events             # ball path -> ball.csv; passes, shots, goals, tackles -> events.csv
uv run pitch-eye render             # draws the ball too once ball.csv exists
uv run pitch-eye analyze            # adds the score, goals and each player's counts to report.html / ranking.pdf
```

```mermaid
flowchart LR
  A[balls.npz: every ball-like box] --> B[drop still objects, boxes the wrong size, boxes on a shirt]
  P[poses.npz: skeletons near the ball] --> B
  B --> C[ball path: best chain of candidates frame to frame]
  C --> D[possessions: touches at the ankles, else distance]
  P --> D
  D --> E[passes / shots / tackles: who has it next]
  C --> F[kick-offs: ball resting on the centre spot]
  F --> G[goals: last time out of sight near the goal before it]
  E --> H[events.csv]
  G --> H
  H --> I[events_review.json: corrections after checking on video]
  I --> J[analyze / day]
```

**Ball path** (`tracking/ball.py`). YOLO calls shoes, heads and cones a ball too, so every candidate is kept (confidence ≥ 0.05) and the path is chosen from how candidates move: something lying in the same 0.5m cell for 10s or more is not the ball; a box much larger or smaller than a ball at that spot on the pitch is not either (real balls are 1.3–2.2× the expected size because of motion blur, kept: 0.9–3.5); one in the top 70% of a player's box is on a shirt, unless a skeleton shows it within 0.3 body heights of an ankle and nearer than a wrist or a hip (a player near the camera dribbling has the ball high up in their box: without this the ball at a dribbler's feet was lost for ~3s). The path is then the cheapest chain through the rest (cost per metre moved, per frame without the ball, per jump), gaps up to 0.5s filled (`filled` = 1).

**Skeletons** (`detection/pose.py`, `pitch-eye pose`). YOLO-pose (`weights/yolo26m-pose.pt`, 17 COCO keypoints) on a padded crop of every tracked player within 5m of the ball, at 320px per crop: a far player is too small for pose on the whole 4K frame. Needs `detect-ball` and `clean` first.

**Touches.** With `poses.npz` (picked up by `events` when present) a player has the ball when they touch it, read in the image, not on the pitch plane: an ankle within 0.3 body heights of the ball, and the ball slowing down (< 0.1 body heights per frame over 4 frames before or after) or changing direction there. A ball in the air is placed far behind the player under it on the pitch plane, and a ball rolling past a player within 1.2m is no touch; both were read as possessions by distance. A one-touch pass counts (no minimum time). While the ball is hidden for a moment (often behind the leg that kicks it: a keeper's clearance), its interpolated spot and its velocity either side of the gap are used. A player near the ball with no skeleton in that frame (their box was lost) falls back to distance, and then needs 0.15s as without skeletons. A defender's lone touch while pressing, followed within 0.6s by an opponent having the ball, is not a possession: the opponent kept it. The keepers' teams are still read from possessions by distance: a keeper holds the ball in their hands, not at their feet.

```mermaid
flowchart LR
  A[ball row] --> B{ankle within 0.3 body heights?}
  B -- yes --> C{ball slows or turns?}
  C -- yes --> T[touch: that player]
  C -- no --> N[rolling past: nobody]
  B -- no --> D{nearest within 1.2m has no skeleton?}
  D -- yes --> T2[that player, by distance]
  D -- no --> N
```

**Events** (`analytics/events.py`). Without skeletons, a player has the ball while it is within 1.2m of their feet for 0.15s or more. Between two possessions:

| The ball goes | Event |
|---|---|
| to a teammate | completed pass |
| from within 22m of the other goal: fast toward its mouth, or to its keeper (a save), or out over its end line within 2.5s | shot (on target: a goal or a save; off target: wide) |
| to an opponent 3m or more away, or off the pitch | missed pass |
| to an opponent closer than 3m | tackle won by the opponent, and the player counts it as dispossessed ("Bị cướp bóng" in the report; back and forth within 0.6s: one duel) |
| not to a teammate, kicked away fast (≥ 8 m/s) from within 10m of the own goal | clearance, not a missed pass |
| not to a teammate, from a lone touch (with touches: the ball never controlled) | nothing: a block, a poke, a header |

The goalkeepers wear no bib: each joins the team they roll the ball out to more (two keepers: on different teams).

**Goals.** The right goal (x = 50) projects beyond the right edge of the picture: a goal there is never seen going in. Goals are read from kick-offs instead: the ball resting ≥ 2s on the centre spot, lying still (within 0.5 m) for ≥ 1.5s of it, not at the start of the video, means the team kicking off just conceded (a ball dribbled slowly across the spot is no kick-off; two rests before the same kick-off make one goal). The goal went in when the ball was last lost from sight (≥ 1.5s) near the conceded goal before that kick-off; if the ball was seen only by the net between two such gaps, it was being fetched and the earlier gap is the goal. Likewise a ball lost from sight on the goal line (≤ 1 m) and then seen only coming away from it, with no touch by the scoring team, was carried back to the centre: that gap is the goal, and none before it. The scorer is the last player to have had the ball before that, if they are on the scoring team; if the other team had it last, nobody is named (`player = -1`, "không rõ" in the report). The assist goes to the teammate whose pass started the scorer's possession. Passes and tackles between the goal and the kick-off are dropped. `seen` says whether the ball was seen entering the goal.

**Checking.** Each event has a key (`"83.4 pass 480"`, time, kind, player). After checking on video, corrections go in `events_review.json` in the session:

```json
{"drop": ["83.4 pass 480"],
 "set": {"287.8 goal -1": {"player": 803}},
 "add": [{"time_s": 301.0, "kind": "shot", "outcome": "off_target", "player": 234, "team": 0}]}
```

`analyze` and `day` read the reviewed events; a key that matches no event is an error, not silently ignored.

**How good it is.** Touches against distance, chapter 4 of 20261117, five stretches (34–42s, 95–103s, 109–117s, 188–194s, 271–276s) watched every 0.2s: distance got 5 actions right, 4 wrong (a tackle on a player who fell but kept the ball; a pass back to the keeper read as a missed pass; a tackle then a pass read as one missed pass) and missed 6; touches got 11 right and none wrong, 1 unclear. All six chapters, the five missed passes of one player checked: all five were wrong at first (two were their foot put in while pressing the player on the ball, one a clearance, one a dribble along the bottom edge with no box, one unclear); after the pressing, clearance and lone-touch rules two remain (the dribble along the bottom edge, and the unclear one). Clusters of players far from the camera stay hard to call for both. The figures below were checked with distance only.

Chapter 6 of 20261117 (8:52), checked on video by sample: goals all three found from kick-offs (two scorers named, one unseen); 9 of 12 completed passes and 9–10 of 11 missed passes right; tackles were double-counted before duels were merged (5 of 10 right), now 3–4 per video. All six chapters, every goal checked on video: 6 goals (Đỏ 3–3 Vàng), all at the right moment and to the right team after two fixes (a dribble across the spot read as a kick-off; a ball carried back to the centre hiding when it went in); 3 have no scorer (the ball is out of sight, or the conceding team touched it last, as in a goal-mouth scramble). Shots other than goals (13 in chapters 1–4) mostly look right; long shots that roll to the keeper count as saved. Chapter 5 (12 of each checked): 10 completed passes, 8–9 missed passes and 7 tackles right; most errors are tackles in a crowd (who took the ball is unclear) and a tackle read as an intercepted pass. Counts per player are good for comparing who passes and wins the ball a lot, not for single plays. Shots other than goals are found from saves and balls out over the end line only: a shot blocked by a defender counts as a lost ball, and shots toward the right goal that leave the picture are mostly missed. Possessions near the camera are lost when a player's box is cut by the bottom edge.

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
- Team shape is not split into attacking / defending phases yet (possession is now known, see above).
- Goalkeepers are put in a team for events only (by whom they pass to); distances and team shape still list them apart.
- In a 90-minute video with a change of ends at half time, heatmaps and average positions should be split by half.
