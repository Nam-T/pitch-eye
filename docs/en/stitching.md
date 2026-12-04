# Track stitching: the same person after a lost detection

English | [Tiếng Việt](../vi/stitching.md)

`pitch-eye clean` turns the tracker's raw tracks into one track per player (`player_track`):

The whole flow lives in `clean.py` (`clean_tracks`); `cli.py` only writes files and prints results.

```mermaid
flowchart LR
    A[raw tracks] --> B[drop stray head/tail rows]
    B --> C[cut where a track revives after a lost detection]
    C --> D[cut where a track switches to the other team]
    D --> E[team from isolated-frame votes<br/>not enough evidence: unsure]
    E --> F[merge duplicate boxes]
    F --> G[return the original ID after a handover<br/>repeat up to 5 rounds]
    G --> H[appearance from video]
    H --> I[stitch by tier, best first]
    I --> J{review each join:<br/>same appearance before and after?}
    J -- no --> K[undo the join, forbid that pair] --> I
    J -- yes --> L[propagate team + ID back across the chain]
    L --> M[player gallery: learn from long chains<br/>re-check each segment, reclaim fragments]
    M --> N[fill positions where nothing was detected<br/>filled column]
    N --> O[smooth trajectories<br/>Kalman + RTS]
```

```bash
uv run pitch-eye clean                    # latest session, video taken from the session: appearance is compared
uv run pitch-eye clean tracks.csv -o out.csv   # custom paths, no video: only stitches gaps <= 3s
```

## 0. Team-aware tracking (`tracker.py`, before `clean`)
`pitch-eye detect` runs YOLO once and stores every on-pitch box together with its torso colour (`outputs/<date>/<video>/detections.npz`). `pitch-eye track` learns the two bib colours from those same boxes and then runs ByteTrack. It takes only a few seconds, so it can be tuned and re-run freely.

Plain ByteTrack matches only on box overlap. On the sample video, a track that had just lost its detection repeatedly "revived" on an opposing player standing in exactly that spot (~24s: yellow track 4 jumped to a red player; ~51s: yellow track 100 jumped to red player 13). The tracker was therefore made team-aware:
- Every box gets a kit label: team 0, team 1, no bib (sat <= 0.05, or a coloured shirt farther than 1.5 x `max_distance` from both bibs), or unknown (shadow, facing away, occluded).
- Each track remembers its last 90 kit votes (~3s). Once it has >= 10 votes and >= 80% of them agree on one kit, the track's kit is considered **confirmed**.
- A track with a confirmed kit is **never** matched to a box with a different confirmed kit (in both the high-score and low-score box matching rounds). "Unknown" boxes can still be matched, so players who face away or stand in shadow do not lose their ID.

`split.py` still runs inside `clean` as a safety net for jumps that slip through (for example, a new track that does not yet have enough votes).

## 1. Team assignment (`teams.py`)
2-cluster k-means on torso colour (Lab a, b). A track belongs to a team only when its colour is **close enough** to that team's bib colour (<= 0.6 x the distance between the two bib colours). Other shirt colours (the goalkeeper in blue) → `team = -1`, rather than being forced into the nearest team. Goalkeepers also need stitching, so assigning a goalkeeper to the wrong team changes their ID (two segments from different teams are never stitched).

## 1b. Unsure means no verdict yet, then infer backwards (`split.vote_teams`, `stitch.py`)
A track's team colour is trusted only from frames where the player is **standing alone** (the box touches no other box). In the sample video at 10s, red player 1 is pressed against yellow player 42: in 13 frames, 12 read as yellow (the bib colour of the player next to him), and only 1 frame was isolated. The system had concluded "yellow team, ID 41".

Rule (`vote_teams`): a track's team is computed **only** from the kit votes of isolated frames (same kit labels as the tracker: team 0, team 1, no bib). < 5 votes, or the top kit has < 70% of the votes → `team = -3` (**unsure**); a "no bib" majority → `-1`.

Two additions from the 20261117 match:
- **Pale shirts.** A bib reads as a bib in most isolated frames (>= 87% for every player on both sample matches). A white goalkeeper shirt under the floodlights is pale (saturation ~0.15, which casts no vote) and turns faintly yellow in a few frames, which used to make it a "yellow" majority. If fewer than 50% of a track's isolated frames read as its top bib, it is **unsure** (`VoteConfig.min_bib_share_of_clear`).
- **Re-vote after handovers.** An unsure id that gets its player back (section 3b) now holds that player's clear frames, so it is voted again. Otherwise 26 crowded frames that read the wrong bib took a red player's 54s back, stayed unsure and were stitched into a yellow player.

Previously the team came from the median torso colour over the whole track. When a player ran through a glare zone the bib washed out, the median fell to "no bib", and the video drew a **white** box for a yellow/red player (in the sample video: red track 159, yellow track 272). With voting, every track >= 15s in the sample video has >= 94% of its votes for one kit; only the two goalkeepers are "no bib".

An unsure track is **not forced into any team**. The stitching step may join it by position to a chain from either team, and that chain then **propagates** its team and ID back onto it. A chain never contains both bib colours: if within one stitching round red → unsure → yellow occurs, the second join is dropped. A track that cannot be joined to anything keeps -3; the video draws it in grey with the label `?<id>`, awaiting the naming step.

Tried and dropped: letting the tracker ignore the colour of boxes that touch another box. This removed the team-switch block exactly when two players touch; in the sample video at 51s a red track moved onto a yellow player. The tracker still blocks while players touch; tracks that get wrongly cut because of contaminated colour are repaired by the rule above.

## 1c. Stray head/tail rows (`split.trim_stray_ends`)
ByteTrack sometimes "revives" a lost track on an arbitrary box for 1–2 frames and then loses it again. A head or tail of a track with <= 3 rows, separated from the rest by >= 0.3s, is dropped. In the sample video, one such row at the end of player 4's track (25.46s, after a 0.8s gap) made the track overlap in time with the next segment, so it could not be stitched. This rule affects 6 tracks.

## 1d. A track revived after a lost detection is a new segment (`split.split_at_gaps`)
When a track loses its detection, ByteTrack keeps it for 2s and can "revive" it on **anyone** standing near that spot, teammates included. In the sample video, track 336 was lost for 0.8s and then revived on a different person at 100.1s, who carried over the old ID. Therefore every gap >= 0.5s in a track is cut into a new segment. The stitching step then decides again, with full position + appearance evidence, whether the later segment is the same person. If it is, the segment is rejoined right away (short gap, same place), so this rule does not break chains. The sample video has 23 such cuts.

## 2. Cutting at ID swaps (`split.py`)
The tracker sometimes jumps from one person to another (crowding at the goal, players crossing paths). Every frame of a track **votes for the bib colour** it sees (frames that touch another box, or where the torso has little colour, do not vote). The vote sequence is read over the **whole track**; a colour must hold continuously for >= 2s (>= 15 votes) to count as one person; where it switches fully to the other team's bib colour, the track is cut.

Measured on a real match:
- The tracker sometimes jumped to another person and back while the two boxes **never touched**, so the whole track must be read, not only the moments of contact.
- Colour flips < 2s were all false alarms: an undetected opponent running in front, lighting, a box drifting onto the grass at the end of a track. Real swaps hold the other team's colour for many seconds.
- "No bib" votes are discarded: bibs in shadow and the goalkeeper's blue shirt both hover around the colour threshold.
- **Appearance (undershirt) is not used for cutting**: the largest before/after change at a risky moment turned out to be the SAME person running from a bright area into a dark one. Lighting changes appearance more than the difference between two teammates.

Limitations: swaps between two players of the **same team** are not cut yet; short swaps < 2s are left as is.

## 3. Merging duplicate boxes (`duplicates.py`)
When someone passes in front of a player, the detector sometimes draws one large box covering both and sometimes a separate box for the player, and the tracker assigns a new ID to the second box. The two IDs **alternate on the SAME person** (sample video: player 5 is sometimes 5, sometimes 72). A short track (<= 10s), same team, always close (median <= 2.5m) to a longer track and **rarely present in the same frame** as it (<= 30% of frames) → merged into that track; in frames where both exist, the duplicate box is dropped.

Two teammates running side by side are different: both are detected in the same frames (> 90%), so they are not merged. Sample video: 4 duplicate boxes (44/72 measured 11% shared frames; close teammate pairs 74–100%).

## 3b. Returning the original ID after a handover (`duplicates.py`, `find_handovers`)
The tracker sometimes assigns a new ID to a player **while the old ID is still alive**; then the old ID ends and the new ID continues. Stitching never joins two segments that overlap in time, so previously the player lost the original ID, and the new segment was stitched to the wrong person. Example from the sample video: at 34.8s track 147 takes over the player carrying ID 42, and player 4's chain "steals" that segment.

Rule: segment B starts while A is still alive, A ends within <= 2s afterwards, B lives longer than A, same team, and while both are alive the two boxes are one person. Then B **takes A's ID**; in frames where both exist, the original ID's box is kept. Chained handovers (A→B→C) all return to A; each ID receives/hands over at most once (the most overlapping box wins).

"The same person" means satisfying **one of three** conditions:

| Measure (median while both alive) | Same person (checked visually) | Different person (checked visually) | Threshold |
|---|---|---|---|
| Distance on the pitch | 0.07–0.48m | >= 1.2m | <= 0.6m |
| Image box IoU | 0.49–0.82 | <= 0.32 | >= 0.45 |
| Head-top offset (unit: box width) | 0.09–0.29 | >= 0.33 | <= 0.25 |

IoU is needed because on the far side, when a player's feet are occluded by someone else, the box shrinks and the foot point jumps by metres. The 51s case in the sample video: player 13 is 4.3m apart on the pitch but has IoU 0.54. The head top is needed because sometimes one box covers only the upper body while the other includes the legs: low IoU, foot points far apart, but the heads still coincide.

- Teams must be compatible: same team, or one side "unsure".
- A **new** ID whose team is "unsure" may not take over a player. In the sample video that is a box covering two people (track 120 at 27–29s): letting it take the ID would pull the player's trajectory along with the box.
- Handovers are searched repeatedly for up to 5 rounds (after merging, tracks are re-summarised and the search continues), because after cutting at revivals (section 1d) a player can go through several consecutive handovers.

## 4. Appearance (`appearance.py`)
Lab colour histograms of the **undershirt sleeves (outside the bib), shorts, socks/shins, and shoes**, with grass pixels removed and CLAHE brightness equalisation. Every clear box (touching no other box, conf >= 0.5, height >= 60px) is sampled every 5 frames in **a single pass over the video**; each track is aggregated from its sharpest 70% of crops. < 6 crops → appearance unknown.

Measured (same person: start vs end of a long track; different person: teammates with the same bib present at the same time):

| Appearance distance | <= 0.22 | <= 0.30 | <= 0.45 |
|---|---|---|---|
| Same-person pairs kept | 23% | 70% | ~100% |
| Different-person pairs let through | 0.4% | 6% | 54% |

Tried and rejected: brightness normalisation against grass colour (the pitch is mowed in stripes), YOLO features (AUC ~0.65), off-the-shelf OSNet/OSNet-AIN re-ID models (AUC ~0.80, worse than colour comparison from a high camera angle).

## 5. Stitching rules (`stitch.py`, the longer the gap, the stricter)

| Tier | Gap | Conditions | Scenario |
|---|---|---|---|
| short | <= 3s | same team, reachable (8 m/s + 3m), appearance <= 0.45 if known | occlusion, crowding; appearance **blocks quick substitutions** |
| medium | <= 10s | as above + appearance **required** <= 0.30 | lost track mid-pitch |
| long | unlimited | appearance <= 0.22 **and** better than every other candidate by >= 0.03 | **leaves for a drink and comes back** |

**Nobody vanishes mid-pitch.** Substitutions and drink breaks both happen at the pitch lines. If both the point of disappearance AND the point of reappearance are >= 2m from every line, the gap is <= 10s and the distance is reachable, then appearance **may not block** the join and is used only to rank candidates (the link records `interior: true`). Sample video: a player dribbling with his back to the camera lost detection for 1.5s, with a measured appearance distance of 0.48 (above the 0.45 block threshold) even though it was the same person.

- **Nobody vanishes mid-pitch, but no blind joins either**: if the tier requires appearance (medium, long) and one side has no measured appearance, the mid-pitch rule may not bypass that requirement. In the sample video, 295 → 348 (10s gap) was once stitched purely for being "mid-pitch", and they were two different people.
- An "unsure" track without appearance may only be stitched when the gap is <= 1s and the offset <= 2m. A box covering two people at 100s (track 349) once jumped into player 8's chain this way.
- Each tier does one-to-one matching **best first** (greedy by cost): the most certain pair is joined first. Hungarian optimises total cost, so it sometimes trades one clear pair for two doubtful ones. Matching runs on the chains already stitched in the previous tier; a chain's appearance is aggregated over all its segments.
- Two tracks present at the same time are never stitched (they are two people).
- 3m position tolerance: right at the goal, the net hides the feet and the foot point is offset (goalkeeper "standing behind the line" at -1.2m).
- Junk tracks: < 1s, or mean conf < 0.5, or **short <= 3s with conf < 0.6**. In the sample video, short low-conf tracks were boxes covering two people at once (yellow and red bibs in one box). Stitching one into a chain would carry one person's ID over to the other (the player 4 case at 25s). Genuinely short tracks (a player standing behind the net) have conf >= 0.65.
- **People off the pitch** (spectators, substitutes warming up): < 50% of their time inside the pitch lines (0.5m tolerance) → dropped and recorded in `sideline_tracks`.

### Review (backward check, `review_chains`)
After stitching, each join is checked against **everything** observed: the aggregated appearance of all segments **before** the join versus all segments **after** it, over the whole chain. A short segment can look like the wrong person, but after 30s more of observation both sides must look alike if they are one person. If the worst join has a distance > 0.42 it is undone; that pair is forbidden and the whole stitching runs again. Up to 5 rounds; undone joins are recorded in `.meta.json` (`reviewed`).

| Before/after the join (aggregated over the chain) | Distance |
|---|---|
| Same person (checked visually) | <= 0.35 (one blurry case at 0.38) |
| Different person (checked visually) | 0.48–0.50 |

In the current run no join is undone any more: the errors it used to catch (blind joins, two-person boxes) are now blocked at the source by the rules above. It still runs as a safety net.

Principle: **a wrong join is worse than a missed one**. A wrong join merges two people's stats; a missed one is fixed in the manual naming step. The medium/long thresholds were tightened after visual inspection: every correct long link has a distance <= 0.21, one wrong link was at 0.254; one wrong medium link was at 0.353.

## 6. Player gallery (`identity.py`, after stitching)
Fixed colour histograms separate teammates only at AUC ~0.90, because lighting across different areas of the pitch changes one person's colours as much as the difference between two teammates. But after stitching, the long chains (>= 30s) are effectively **a photo album of each player in this match**, taken from every side and in every area of the pitch. LDA on those crops learns which colours distinguish **exactly these people** and which colours only vary with lighting/pose.

Measured on the sample video by holding out a 5s segment of one player from the album at a time, then asking "who in the whole team is this segment" (without using position or time):

| Comparison method | AUC | Same-person pairs kept at 1% different-person pairs let through |
|---|---|---|
| Colour histogram (current stitch) | 0.89 | 47% |
| Aggregated by view front/back/left/right (by running direction) | 0.89 | — |
| Against the most similar crop in the gallery | 0.89–0.91 | 34–42% |
| Against crops from the same pitch area | 0.90–0.92 | 48–49% |
| **Learned from the match album (LDA)** | **0.96–0.97** | **64%** |

Guessing the nearest person: 95.3% correct. Accepting only when the nearest person is **clearly** closer than the second (ratio >= 1.6) and the distance <= 0.20: 99.2% correct (2 wrong / 249), accepting 89% of segments.

Storing by view (front/back/left/right) **was tried and did not help**: splitting by view leaves fewer images per part, so it is noisier, and the bottleneck is the colour feature, not the aggregation. Learning from the album addresses exactly that.

Two tasks, both using the strict rule above:
- **Backward check**: each segment of a long chain is compared with the album learned **without it** (the player still has >= 30 crops). A segment that is clearly someone else is split off into its own fragment.
- **Re-identifying returning players**: a fragment (>= 6 crops) is assigned to a player in the album if it is clearly that player, that player is not on the pitch at the same time, and the distance is reachable (8 m/s + 3m).

### No substitution means no new player (`--no-subs-before SECONDS`)
This is match information that only a viewer knows. For example, in the sample video the first substitute enters at 2:03, so pass `--no-subs-before 123`. Before that cutoff, every fragment **must** be one of the players already playing. The fragment is assigned (recorded as `roster`) to the only / nearest player among those who **could** be it (same team, not on the pitch at that moment, reachable), with relaxed thresholds: distance <= 0.25, and if several players are possible, ratio >= 1.3. At that level, the test without excluding anyone is 98.1% correct. Two additional guards:
- Across the whole team, the person this fragment is **most similar to** must be one of the people who could be there. If the fragment is most similar to someone currently on the pitch, it is not forced onto anyone.
- An "unsure" fragment (a box covering two people) is never forced.

Sample video (`--no-subs-before 123`): fragment 422 (115.6–122.7s) can only be red player 13. Appearance matches (0.16), and the images confirm the same long-sleeved navy undershirt and dark shorts → assigned back to 13. Fragment 449 starts at 122.7s (2:03), orange shirt, and is the substitute: it keeps its new ID, and 13 leaves the pitch at exactly that moment.

Sample video: 67 segments checked, **none identified as someone else**. This is a check independent of the stitching step, and it confirms the chains. Without `--no-subs-before`, fragment 422 is most similar to player 13 (distance 0.16) but the ratio is only 1.39 < 1.6, so it stays separate. `.meta.json` records every split/reclaim under `identifications`.

## 6a. A track that jumped onto a teammate (`swaps.py`, with `--no-subs-before`)
Two teammates brush past each other and ByteTrack sometimes carries an id from one to the other. The bibs are the same colour, so section 2 cannot see it. On 20261117 at 84.1s track 158 jumped 2.6m onto a teammate, and the two players swapped ids for the rest of the match.

Candidates: every contact between teammates (< 2.5m in the same frame) and every **lasting** jump of a track (median position over 0.3s after vs before moves >= 1.5m), paired with each teammate seen within 2.5m of where it landed in the 2s before (the teammate's own track had been lost 1.5s earlier). A candidate is cut only if, in the identity space of section 6:
- the track looks different after than before (up to 10s each side): >= 0.25. Same track, 10s halves on that match: median 0.09, 95th percentile 0.21, max 0.28; the swap: 0.41;
- and looks like the teammate: 1.5x nearer to it than to itself before (the swap: 0.21 vs 0.41).

With no clear crops on one side (a crowd at the far line), a lasting jump is cut on its geometry alone, only when both ends say two people were there: the teammate's track ended at most 2s before the jump (it took their place), and a new track of the team starts within 1s, within 2.5m of where the jump left from (someone picked up the player it left), with at least 0.5s of the track after the jump. With crops on both sides appearance still decides. Second chapter of 20261117: two such cuts. At 5.4s a track jumped 4.5m in 0.3s from one yellow player onto a teammate lost there 0.4s before, and a new track started 0.3s later where it left; uncut, the two players' names were swapped for the whole chapter. At 153.7s a box around a red and a yellow player jumped 7m onto a yellow player.

The cut goes at the largest foot jump, the rest becomes a new track, and the closed roster (6b) decides whose it is. On 20261117: one cut, the right one. Ids are renumbered when a path changes (a path keeps the id of the player most of it was): after this fix the two players' numbers swapped for the whole match, so the names file had to follow.

A lasting jump between kits is cut too (`find_kit_jumps`), whatever the crops say: at least 3s on one side with at most 20% of the rows wearing a bib, and on the other at least 60%. Bib votes (section 2) do not cut "no bib" to "bib", because a bib in shadow reads as no bib for a moment; seconds of it right before a jump are not shadow. Fourth chapter of 20261117, 362s: a track stood 18s on the goal line as the navy goalkeeper (0.02-0.13 of the torso coloured), jumped 10m and followed a yellow player (0.6-0.9) for 50s; uncut, the yellow player's path could not take it (it overlapped their previous piece by 3s) and two yellow players were exchanged for the rest of the chapter.

## 6b. Closed roster: exactly the players on the pitch (`roster.py`, `--no-subs-before`)
Stitching joins only when sure, so an unsure piece becomes a new id: on the 5:45 match of 20261117 that left 58 ids for 14 people. When no substitute came on before `--no-subs-before`, the number of people is known (6 bibs per team, 2 goalkeepers), and every piece seen before then is split into exactly that many players at once.

```mermaid
flowchart LR
  A[pieces after stitching + gallery] --> B[groups: team 0 x6, team 1 x6, goalkeepers x2<br/>pale unsure pieces join the goalkeepers]
  B --> C[cost of piece b following piece a<br/>uncovered time + speed needed + appearance]
  C --> D[Hungarian: K paths cover the pieces<br/>a piece may point to itself: dropped]
  D --> E[exactly K ids per group]
```

Per group it is a minimum-cost path cover with exactly K paths, solved as one assignment problem (`scipy.optimize.linear_sum_assignment`, < 1s for hundreds of pieces):

| Cost | Value | Why |
|---|---|---|
| time a player is not covered | 0.05 / s | dropping a piece costs its length, so long pieces are kept |
| a player first seen after the start / last seen before the end (> 2s) | 1.0 | nobody comes on or goes off: without it, two pieces of one player cost the same in two free places as joined |
| a player never seen | uncovered time + 2.0 | worse than entering and leaving |
| speed needed across a gap | 0.2 x distance / reach | reach = 8 m/s x (gap + 0.6s) + 3m; beyond it: impossible |
| appearance | distance in the identity space (section 6) | a piece with < 20 crops is seen through its whole chain; unknown: 0.15 |

- Ends are the median position over the first / last 0.3s: the first and last box of a track are often cut, which moved an end by up to 4m and made a 45s piece "unreachable".
- Two pieces of one player may overlap by up to 1s (the tracker briefly had two boxes); the frames both cover keep the more confident box (`one_box_per_player`). With no overlap allowed, a 38s piece was dropped for overlapping 0.1s.
- A piece that fits no player is **dropped**, not given a new id. On 20261117: 24 pieces, 124s, the long ones people walking along the far line (y ≈ 30.7m, no bib).

- A piece whose team is still unsure and whose kit is coloured (a box around two players) is dropped too: the roster has nobody it could be.

20261117 (5:45, no substitution): 58 ids → 14 players (6 + 6 + 2) + 3 short unsure boxes, never more than 6 per team on the map; checked by eye on 14 crops per player spread over the match.

### Substitutions (`--sub TEAM@TIME`)
A substitution changes the roster in a known way: one player of that team goes off and one comes on. `--sub 0@1:18.5` (repeat for each; team as `clean` prints it, time in this video) makes the roster known for the whole video, and each substitution adds to that team's cover:

- a sink at the substitution: one path may end there (the player going off);
- a source at the substitution: one path may start there (the player coming on). A path from one substitution's source to a later one's sink is a player who came on and went off again.

```mermaid
flowchart LR
  K[kick-off] -->|x6| P[paths of team 0]
  S1[sub at t: comes on] --> P
  P -->|x6| E[end of video]
  P --> S2[sub at t: goes off]
```

The time a viewer gives is approximate, and a player going off is often lost under the camera first, so a path may end / start anywhere within ±15s (`sub_window_s`): uncovered time counts from the given time, with no entry cost inside the window. For the player going off there is no entry cost at all, only the uncovered time: on 20261117's sixth chapter a yellow player was last seen 31s before the time given, and with the entry cost their path ended on a teammate's 17s piece to reach nearer it. Which player went off and which came on is left to the cover: their pieces stop linking (appearance, position) at that moment.

A player who played earlier that day and comes back on keeps their id: `--sub 0@3:32=254` makes the path that starts at that substitution player 254, and `clean` copies the names of every id it shares with the previous video (not only those carried over), and for a player back on after sitting out the previous video it takes the name from the latest earlier video of the day that has one, so the name and the day's totals follow.

The fill step (section 7) holds a player only while the roster has them on: a player who went off is not held after their last sighting, one who came on not before their first.

The gallery step (section 6) forces a fragment onto a player already playing only before the first substitution's window.

### Next video of the same match (`--after DAY/VIDEO`, default: the previous GoPro chapter)
A GoPro splits a long recording into chapters (GX01xxxx, GX02xxxx, ...): the second starts the moment the first ends, with the same people on the pitch. `clean` of GX023494 finds the session of GX013494 on the same day by itself (`session.previous_chapter`; `--after` names another, `--no-after` turns it off) and, with a closed roster, carries its players over (`carry.py`):

- the players on the pitch in its last frame: id, bib colour (bib teams are matched by colour, team numbers differ between videos), last measured position, and the appearance of their clear crops over that whole video (read from its source video); players who went off are kept too, as a gallery;
- each starts one kick-off path of their group: the cost to its first piece is a link from where and how they were last seen (gap, reach, appearance), never an entry cost: they were on the pitch, a late first sighting is just a gap;
- the path keeps their id from the previous video, and `names.json` of this session gets their names (and the team names).

```mermaid
flowchart LR
  P[GX013494 last frame<br/>14 players: id, position, crops] --> R[GX023494 roster<br/>kick-off paths start from them]
  R --> I[same ids + names in both videos]
```

Without it, each video numbers its players anew, and short pieces at the very start can go to the wrong teammate: on 20261117 the first 6s of two red players crossed (a player hidden for 6s), and two yellow players' first seconds too. With it, every carried player starts within 0.4m of where they ended (two who were not detected at the cut: the first sighting is 4-6m on, after 1-4s), and the crops of all 14 match chapter 1.

20261117, second chapter (8:52): the times the viewer gave were 48s late on this video (the gap between the two, 172s, matched an exit at the near line at 78.2s and an exit + entry at 251.5s, 173s apart), so `--sub 0@78.5 --sub 0@251.5`. 636 track ids → 16 players: 6 + 6 + 2 who start and 2 substitutes. Red: the player in a navy undershirt goes off at 78s, a player in white shirt and shorts comes on at 80s; a player in white sleeves and orange boots goes off at 248s, one in an orange gradient shirt with blue sleeves comes on at 251s. Checked by eye on 12 crops per red player. With the viewer's times as given, the window missed both changes and the cover joined the wrong players.

#### Gallery labels: who each piece is, from the previous video
Links only compare neighbouring pieces, so a path can drift from one player to a look-alike teammate one step at a time. The previous video's players (all of them, those who went off included) are a gallery, and every piece with at least 20 crops of its own is compared with it, in an identity space learned on the previous video's players only. Not on this video's own chains: these may still mix two look-alikes, and on 20261117's sixth chapter a space learned from them left the pieces of a yellow player in red shorts unlabelled (the one learned on the previous video put them 0.08-0.10 from their player, at least 3.8x nearer than anyone else). Links between pieces keep the match's own space, which also knows the players who came on in this video: compared in the previous video's space, the second chapter's two newcomers were swapped.

| Nearest player | Next nearest | Label |
|---|---|---|
| ≤ 0.12 | ≥ 1.5x further | that player |
| ≤ 0.20 | ≥ 2.5x further | that player (blurred or badly lit crops) |
| ≥ 0.22, in a team taking someone new (a `--sub` without `=ID`), from that window on | | someone new |
| otherwise | | none |

Joining two pieces labelled differently, starting a carried player's path (or a returning player's, `=ID`) on another player's piece, costs `mismatch_cost` (2.0, as much as a 40s gap).

20261117, third chapter (8:52, `--sub 1@2:18.5 --sub 0@3:32.5=254`; an outsider without a bib who walked to the camera at 3:29-3:51 is dropped as a piece that fits no player). Without labels, two yellow players in red shorts, and two in white sleeves, crossed at 15s and 316s. With labels at a single 0.17 threshold for "someone new", two blurred pieces of the returning red player (0.18-0.19 from their own centre) were labelled new, their path broke, and from 315s they and a teammate were swapped. Right pieces were 0.04-0.20 from their player and at least 2.5x nearer than anyone else when over 0.12; the newcomer's pieces were 0.23-0.37 and at most 2.2x: the table above separates them. 659 track ids → 16 players, all checked on 12 crops each.

#### Repairing whole paths (`_repair`)
The cover compares neighbouring pieces only, so labels cannot stop a path that drifts through pieces without one: a 10s piece with too few crops, or a substitute nobody named, who looks like no one in the gallery. After the cover, every pair of paths of a group is tried for swaps: a stretch of one path (from one of its pieces to another, or to its end) trades places with the pieces of the other path over the same time, if both paths stay possible and their total cost drops. The two paths may be cut at different times, wherever both still link up. The cost is what the cover pays for each path (from its carried player or substitution, the links, to its end) plus `mismatch_cost` for every labelled piece on someone else's path, so the gallery now weighs on the whole path. A path keeps where it starts (its carried player, or the substitution it came on at): its new first piece must still fit there. Two tails take their ends along, so who went off at which substitution (or stayed on) can change too.

Also, a long piece (60+ rows) in a bib chain with at most 30% of its rows wearing a bib is put with the goalkeepers: stitching had joined the white goalkeeper's last 3 minutes to a red player's chain (0.14-0.22 coloured; bib pieces of that size were never under 0.50, keepers never over 0.24 on that day), and the roster gave them to the red player.

20261117, fourth chapter (8:52, `--sub 1@1:18 --sub 0@4:14=4`: a yellow player goes off for someone new; the red player who came back on in the third chapter goes off again, and the one who went off in the second comes back). 686 track ids → 16 players. The three fixes above (kit jump, pale piece, repair) were each needed: without them the white goalkeeper was a red player from 326s and two yellow players were exchanged from 352s. The first run had only the red substitution: the newcomer (0.33-0.39 from everyone in the gallery, unlabelled) was taken for the yellow player who went off, which the repair could not see; with the yellow substitution given, the path splits at 81s. Checked on 12 crops per player.

20261117, sixth chapter (8:52, `--sub 1@0:20=513 --sub 1@5:20=13 --sub 0@7:13=254`: three players who sat out come back on). 665 track ids → 17 players. The cover sent the wrong yellow players off twice: a player in red shorts (last seen at 10s, then hidden for 17s) went off at 0:20 instead of a look-alike who walked off at the line at 25s, and from 5:20 the first one's pieces went to the returning player while the player going off kept running. Three changes were needed: gallery labels in the previous video's space (in the match's space these pieces had none), tail swaps that take their ends along with cuts at different times on the two paths, and no entry cost for a player going off (last seen 31s before the time given). Chapters 3-5 came out unchanged; in the second, 15s of a red player before they went off, dropped until then, are kept. Checked on 12 crops per player.

## 7. Nobody vanishes from the map (`fill.py`)
A player on the pitch cannot vanish, but the detector flickers: occlusion by teammates, running into the blind spot below the camera, motion blur during sprints. Left empty, every statistic (time on pitch, distance, heatmap, formation) would read it as "not playing". `clean` adds a row for each missing frame, with a `filled` column:

| `filled` | Meaning | Position |
|---|---|---|
| 0 | detected | measured |
| 1 | between two sightings of the same person | linear interpolation; running distance is **under**counted rather than invented |
| 2 | before the first / after the last sighting, when the match tells us the person is playing (`--no-subs-before`) | hold the last known position: we only know they are on the pitch, not where |

Not filled:
- Gaps > 20s where both the disappearance and the reappearance are <= 2m from a line: treated as leaving the pitch (drink break).
- "Unsure" tracks (boxes covering two people).
- Hold-position rows (2) never give a team more than 6 bib-wearing players (the two goalkeepers are in the no-bib group), and the earliest-appearing player takes priority. In the sample video the substitute is first seen at 122.7s, before the 123s cutoff, so without this constraint they would be "held" from the start of the match.

Filled rows have `track_id = -1`, `confidence = 0`, and **no image box**. The video draws them as **hollow** dots on the map and draws no box. Use `--no-fill` to disable.

Sample video (`--no-subs-before 123`): 6971 rows added (~3.9 player-minutes). Before 2:03, **every frame has the full 6 + 6 bib-wearing players and 2 goalkeepers**. After 2:03, red player 1 (last seen at 119.8s) is no longer filled, because after a substitution it is no longer certain who is on the pitch. The most filled are player 1 (43s of in-between filling, mostly in the blind spot near the camera) and player 2 (30s).

## 8. Trajectories as smooth as a real person's (`smooth.py`)
Positions come from the bottom of the box, and the box jitters a few pixels every frame. On the far side, 1px ~ 0.15m. Measured on the sample video against a rolling median:

| Zone (m from the near sideline) | 0–15 | 15–20 | 20–25 | 25–30 |
|---|---|---|---|---|
| Jitter (90th percentile) | 0.08–0.10m | 0.22m | 0.37m | 0.62m |

3.5% of steps between consecutive frames correspond to > 10 m/s, and 1% to > 21 m/s: nobody runs that fast. There are also jumps of several metres when a box accidentally includes a neighbour's legs.

Each player is run through a constant-velocity Kalman filter + Rauch-Tung-Striebel smoother (looking both forward and backward):
- Measurement noise grows with distance from the camera: 0.06m + 0.00045 · y².
- Acceleration is bounded at σ 4 m/s²: people accelerate, decelerate and turn continuously.
- Unreachable positions (Mahalanobis² > 16) are ignored. If 10 consecutive measurements all point to the same new place, the player really is there: the filter restarts.
- Frames without a detection (`filled`) take the smoothed estimate: a curve instead of a straight line.

Results on the sample video: no step > 10 m/s remains (fastest 8.7 m/s, on par with a sprint). In the zone near the camera, the smoothed path deviates from the median measured point by 0.06m (95%: 0.23m). Acceleration σ from 1.5 to 6 was tried: none had steps > 10 m/s, and 4 follows the measurements most closely while staying smooth. The CSV keeps the raw position in `x_m_raw` / `y_m_raw` and adds `speed_mps` (smoothed speed). Use `--no-smooth` to disable.

## Reading the results
`clean` prints the cuts, the number of IDs per team, the **maximum number of people at once** (6 bib-wearing players per team; the two goalkeepers are in the no-bib group; a sustained excess = wrong team assignment or duplicate boxes) and the number of links per tier. `team` column: 0/1 = team, -1 = no bib, -3 = unsure (could not be joined to any chain). The `filled` column (section 7) distinguishes measured positions from inferred ones. `.meta.json` stores `filled_rows`, `splits`, `duplicates`, `handovers`, `links` (`gap_s`, `distance_m`, `appearance`, `tier`, `interior`), `reviewed` (joins undone during review), `revivals_cut`, `stray_rows_dropped`, `junk_tracks`, `sideline_tracks`. The CSV has a `source_track` column (the original track before cutting).

Sample video (2 minutes, `--no-subs-before 123`): 182 tracks → **18 IDs for 15 people** (14 starters + 1 substitute entering at 2:03). Every starter keeps **one ID for the whole match**: 12 chains cover 0–128.5s (player 29 from 6s), red player 13 until 122.7s (leaves at the substitution), red player 1 until 119.8s; the two goalkeepers have one ID each. The substitute is 449. **No team ever has more than 6 players.**

Visual check: one crop per ID every 3s (~600 crops), plus wide shots at suspicious moments. **No crop shows anyone other than the ID's owner.** All previously wrong cases are now correct: 10s (red 1 used to become "yellow 41"), 24s, 30s, 47s (red 6 used to become 1, and a yellow player got label 6), 51s, 100s.

Remaining (not the wrong person, just not certain enough to stitch):
- 3 "unsure" segments (`?44` 9.7–11.9s, `?120` 27–29s, `?349` 97–101.5s, ~7.5s in total) are boxes covering two people, drawn in grey.
- By time on screen: ~99.5% (1560/1568 player-seconds) is in the chain with that person's correct ID; the rest is the 3 "?" segments above.
- Stretches with no detection at all (for example 12.5–18s in the far corner with no boxes) are left empty.

## Visual inspection
Numbers do not replace looking at images: when changing a threshold, crop both sides of each link / each cut and look. Every threshold here was tuned that way.
