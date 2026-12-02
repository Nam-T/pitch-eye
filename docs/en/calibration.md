# Calibration: clicking pitch landmarks

English | [Tiếng Việt](../vi/calibration.md)

Calibration tells the tool **which position on the pitch (in metres) each image pixel corresponds to**, and corrects the GoPro lens distortion. It only needs to be done **once per camera setup**. Videos recorded in the same session, with the camera not moved, share a single `calibration.json` file.

```mermaid
flowchart LR
  A[Set up camera] --> B[pitch-eye calibrate<br/>click landmarks once]
  B --> C[calibration.json]
  C --> D[Analyse video 1]
  C --> E[Analyse video 2...]
```

## Terminology: near / far, left / right

Landmark names are relative to **the camera**. The camera stands on one side of the pitch, level with the halfway line:

- **near** = close to the camera, at the **bottom** of the image
- **far** = away from the camera, at the **top** of the image
- **left / right** = left / right **in the image**

## Landmark map (top-down view, same orientation as the image)

```
                    sideline_far (far sideline)
   corner_far_left ─────────────── halfway_far ─────────────── corner_far_right
        │                               │                               │
        │                               │                               │
   goal_left_post_far                   │                     goal_right_post_far
   ┃  LEFT GOAL                 center_spot ●                  RIGHT GOAL  ┃
   goal_left_post_near                  │                     goal_right_post_near
        │                               │                               │
 goal_line_left                    halfway_line                  goal_line_right
 (left goal line)                  (halfway line)                (right goal line)
        │                               │                               │
   corner_near_left ────────────── halfway_near ────────────── corner_near_right
                    sideline_near (near sideline)
                                   📷 CAMERA
```

## Two kinds of landmark: lines and points

| | Line | Point |
|---|---|---|
| What it is | **An entire marked line** on the pitch | **A single specific position**, usually where two lines meet or the base of a goalpost |
| Label in the window | `[L]` | `[P]` |
| How to click | **5–10 points spread along the line**, anywhere on the line, covering its full visible length | **Exactly once**, on that position. The window moves to the next landmark automatically |
| Purpose | Measures how much the line is curved in the image, used to **estimate lens distortion** | Gives the tool an exact coordinate on the pitch |

Example: `sideline_far` is **the whole** far sideline, while `corner_far_left` is **a point**, where `sideline_far` meets `goal_line_left`.

## Reference tables

### Lines

| Name | Description | Pitch coordinate |
|---|---|---|
| `sideline_far` | Sideline far from the camera | y = 30m |
| `sideline_near` | Sideline near the camera | y = 0m |
| `goal_line_left` | Left goal line (the left goal stands on this line) | x = 0m |
| `goal_line_right` | Right goal line | x = 50m |
| `halfway_line` | Halfway line | x = 25m |

### Points

| Name | Description | Coordinates (x, y) |
|---|---|---|
| `corner_far_left` | Far left corner | (0, 30) |
| `corner_far_right` | Far right corner | (50, 30) |
| `corner_near_left` | Near left corner | (0, 0) |
| `corner_near_right` | Near right corner | (50, 0) |
| `halfway_far` | Far end of the halfway line | (25, 30) |
| `halfway_near` | Near end of the halfway line | (25, 0) |
| `center_spot` | Centre spot (if marked) | (25, 15) |
| `goal_left_post_near` | Base of the left goal's post nearer the camera | (0, 13.2) |
| `goal_left_post_far` | Base of the left goal's post farther from the camera | (0, 16.8) |
| `goal_right_post_near` | Base of the right goal's post nearer the camera | (50, 13.2) |
| `goal_right_post_far` | Base of the right goal's post farther from the camera | (50, 16.8) |

Coordinates in the tables assume the default 50 × 30m pitch with a 3.6m goal. Coordinate system: **x** runs along the length of the pitch, 0 at the left goal line. **y** runs across the pitch, 0 at the sideline near the camera.

## What to click with the current camera position

A goal set up below the camera hides **the middle section of the near sideline**. However, because of the lens's barrel distortion, **both ends of the near sideline curve upwards and appear in the bottom-left and bottom-right corners of the image**. So click `sideline_near` in those two corners: it is **the only landmark that keeps the near half of the pitch correctly scaled**, and players run a lot there. The point landmarks on the near sideline (`corner_near_*`, `halfway_near`) are not visible. The click window places the near-sideline landmarks at the end of the list.

| # | Landmark | What to do |
|---|---|---|
| 1 | `sideline_far` | Click 5–10 points along the line |
| 2 | `goal_line_left` | Click 5–10 points |
| 3 | `goal_line_right` | Click 5–10 points |
| 4 | `halfway_line` | Click 5–10 points |
| 5–7 | `corner_far_left`, `corner_far_right`, `halfway_far` | Click if clearly visible, otherwise press `n` |
| 8 | `center_spot` | **Only click if the pitch has a marked spot.** The current pitch has no centre spot, so press `n`. Guessing by eye makes the result worse |
| 9–12 | The 4 goalpost bases | **All 4 are required**, exactly where the post meets the ground (not the top of the post) |
| 13 | `sideline_near` | Click points on the visible segments of the line in the **bottom-left and bottom-right corners** of the image |
| 14–16 | `corner_near_*`, `halfway_near` | Hidden, **skip** |

**Why are the goalpost bases required?** Without the near sideline, the remaining lines only locate the far side of the pitch. The tool cannot measure the pitch width without a landmark in the middle of the pitch. The near goalpost bases (y = 13.2m) are that landmark.

**Why are the corners not required?** The tool computes corners from where two lines intersect. For example, given `sideline_far` and `goal_line_left`, it can derive `corner_far_left`. Only click a corner when it is clearly visible. If a corner is dark, occluded, or blends in with lines from an adjacent pitch, skipping it is safer.

## Running calibration

```bash
uv run pitch-eye calibrate <video> --at 10
```

`--at 10` means use the frame at the 10-second mark. Pick a moment when few people are standing on the lines.

**Clicks are saved automatically.** On every click, undo or delete, the tool immediately writes to `outputs/<date>/<video>/calibration.clicks.json`. If the tool crashes, or you quit midway, just rerun the same command and the previous clicks are reloaded. To discard all clicks and start over, add `--fresh`. This autosave file is deleted after a successful save with `s`.

### Keyboard shortcuts in the window

| Key | Action |
|---|---|
| Left click | Add a point to the selected landmark |
| `n` / `p` | Next landmark / previous landmark |
| `u` | Delete the last click of the selected landmark |
| `c` | Delete all clicks of the selected landmark |
| `f` | Fit: compute the calibration and draw the pitch lines (yellow) over the image |
| `o` | Toggle the pitch-line overlay |
| `t` | Show the top-down view |
| `s` | Save and quit (press `f` first) |
| `q` / `Esc` | Quit without saving |

The top-right corner has a **magnifier** that zooms in around the cursor for precise clicking. Text in the window has no Vietnamese diacritics because OpenCV cannot render them.

### Checking the result

After pressing `f`:

- **The yellow lines must coincide with the actual white lines** on the pitch. The green grid shows 5m cells.
- The terminal prints the error **in metres on the pitch** (the pixel value in parentheses is for reference only):
  - `Error on pitch: RMS ...m`: the average error. **Below about 0.5m is good.**
  - Per-landmark error: a landmark with an unusually large error may have been clicked wrongly. Select that landmark, press `c` to clear it, then click again.
  - **Judge by metres, not pixels.** Near the camera, 1m spans many pixels; far away, very few. For example, a 12px offset on the near sideline is only about 0.06m, while an 11px offset at a far corner is already about 1.8m.
  - On the far sideline, **1px corresponds to roughly 0.12–0.16m** along the length of the pitch, about 0.05m in the middle of the pitch, and about 0.02m on the near sideline. That is why landmarks at the far corners always have larger errors in metres. This is a limitation of the camera angle, not a clicking mistake.

After saving (`s`), the tool creates these files:

| File | Contents |
|---|---|
| `outputs/<date>/<video>/calibration.json` | Calibration result together with the saved clicks |
| `outputs/<date>/<video>/calibration_overlay.jpg` | Original image with pitch lines and grid drawn over it |
| `outputs/<date>/<video>/calibration_topdown.jpg` | Top-down view: lines should be straight and the pitch should be a rectangle |
| `outputs/<date>/<video>/calibration_mask.png` | Pitch area (white), used to exclude people on adjacent pitches |

## Changing pitch dimensions and refitting without re-clicking

The default pitch size is **50 × 30m with a 3.6m goal**, defined in `DEFAULT_PITCH` in `src/pitch_eye/calibration/pitch.py`. Each value can be overridden with the `--length`, `--width` and `--goal-width` flags.

Precedence: **command-line flag** → **value in the saved file** → **`DEFAULT_PITCH`**.

```bash
# Re-measured and the goal is 4m: refit from saved clicks, without opening the window
uv run pitch-eye refit --goal-width 4 --video <video>

# Reopen the window to add or fix clicks, keeping the clicks in the saved file
uv run pitch-eye calibrate <video> --at 10 --resume

# Discard all previous clicks and start over
uv run pitch-eye calibrate <video> --at 10 --fresh
```

## When the result is poor

| Symptom | Common cause | Fix |
|---|---|---|
| Reports `Need at least 4 reference points` | Missing landmarks | Click all 4 goalpost bases, and at least 2 points per line |
| Yellow lines match in the centre of the image but are off at both edges | Strong SuperView distortion at the edges | Click more points on the lines **close to the image edges**. Next time, record in **Linear** mode |
| Large goalpost base error (several metres) | Wrong goal width, or clicked the top of the post instead of its base | Re-measure and run `refit --goal-width ...`, or re-click exactly at the base of the post |
| One line is clearly off | Clicked a line from an adjacent pitch by mistake | Select that line, press `c` to clear it, then click again |
| Reports `distortion NOT fitted`, or only `k1, k2, kx` | Not enough clicks for the full distortion model (needs at least 21 constraints: each point landmark counts as 2, each click on a line counts as 1) | Click more points on the lines, about 10 points per line |
| A point landmark is off by nearly 1m although the click looks right | The landmark has no actual marking (e.g. `center_spot` when the pitch has no marked spot) | Drop that landmark: select it, press `c` |

## Tips for the next recording

- Record in **Linear** mode instead of SuperView for less distortion.
- Move the goal set up below the camera so the near sideline is visible.
- If the camera moves between videos, calibration must be redone.

## Lens distortion model

The tool chooses the model automatically based on the number of clicks available:

| Number of constraints | Distortion parameters | Notes |
|---|---|---|
| 21 or more | `k1, k2, k3, kx, kx2` | Full model, suited to SuperView. `k3, kx2` are kept close to 0 unless the data genuinely requires them, to avoid overfitting |
| 15 or more | `k1, k2, kx` | Barrel distortion plus basic horizontal stretch |
| Fewer | none | Homography only |

This model was selected by cross-validation on real clicks (leaving out one landmark at a time and measuring the error) and on synthetic data. A free lens centre was also tried, but it produced physically implausible solutions, so it was dropped.
