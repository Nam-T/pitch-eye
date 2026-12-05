import numpy as np

from pitch_eye.analytics.events import (
    CLEARANCE,
    COMPLETE,
    GOAL,
    MISSED,
    OFF_TARGET,
    ON_TARGET,
    PASS,
    SHOT,
    TACKLE,
    UNKNOWN,
    Event,
    EventConfig,
    Possession,
    _drop_presses,
    apply_review,
    count_events,
    detect_events,
    event_key,
    possessions,
    renumber,
    team_goals,
)
from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.detection.pose import ANKLES, N_KEYPOINTS, Poses
from pitch_eye.tracking.table import TrackTable

FPS = 10.0
PITCH = PitchTemplate(50.0, 30.0, goal_width_m=3.6)
KEEPER_LEFT, KEEPER_RIGHT, A1, A2, B1, B2 = 8, 928, 1, 2, 3, 4
SPOTS = {
    KEEPER_LEFT: (-1, (2.0, 15.0)),
    KEEPER_RIGHT: (-1, (48.0, 15.0)),
    A1: (0, (20.0, 15.0)),
    A2: (0, (32.0, 15.0)),
    B1: (1, (40.0, 5.0)),
}


def _players(duration_s: float, spots: dict[int, tuple[int, tuple[float, float]]]) -> TrackTable:
    frames = np.arange(0, round(duration_s * FPS) + 1)
    cols: dict[str, list[float]] = {k: [] for k in ("frame", "time_s", "player_track", "team")}
    xs: list[float] = []
    ys: list[float] = []
    for player, (team, (x, y)) in spots.items():
        for f in frames:
            cols["frame"].append(float(f))
            cols["time_s"].append(f / FPS)
            cols["player_track"].append(float(player))
            cols["team"].append(float(team))
            xs.append(x)
            ys.append(y)
    return TrackTable(
        {**{k: np.array(v) for k, v in cols.items()}, "x_m": np.array(xs), "y_m": np.array(ys)}
    )


def _ball(legs: list[tuple[float, tuple[float, float]]]) -> TrackTable:
    """Ball moving in straight lines through (time, position) waypoints, every frame."""
    times = np.array([t for t, _ in legs])
    pos = np.array([p for _, p in legs])
    frames = np.arange(round(times[0] * FPS), round(times[-1] * FPS) + 1)
    t = frames / FPS
    x = np.interp(t, times, pos[:, 0])
    y = np.interp(t, times, pos[:, 1])
    filled = np.zeros(len(t))
    return TrackTable(
        {"frame": frames.astype(float), "time_s": t, "x_m": x, "y_m": y, "filled": filled}
    )


def test_keeper_pass_pass_and_a_goal_with_its_assist() -> None:
    # The goal itself is not seen (the right goal is outside the picture): the ball goes
    # out of sight toward it, and the other team kicks off from the centre spot.
    k, a1, a2, centre = SPOTS[KEEPER_LEFT][1], SPOTS[A1][1], SPOTS[A2][1], (25.0, 15.0)
    spots = {**SPOTS, B2: (1, centre)}
    play = _ball(
        [
            (0.0, k),
            (1.0, k),  # the left keeper has it ...
            (2.0, a1),
            (3.0, a1),  # ... rolls it to A1
            (4.0, a2),
            (5.0, a2),  # A1 passes to A2
            (5.5, (40.0, 15.0)),  # A2 shoots toward the right goal; lost from sight
        ]
    )
    kick_off = _ball([(10.0, centre), (14.0, centre), (15.0, (25.0, 5.0))])
    ball = TrackTable({c: np.concatenate([play[c], kick_off[c]]) for c in play.columns})
    found = detect_events(_players(16.0, spots), ball, PITCH)
    assert found.keeper_team == {KEEPER_LEFT: 0}
    got = [(e.kind, e.outcome, e.player, e.other) for e in found.events]
    assert got == [
        (PASS, COMPLETE, KEEPER_LEFT, A1),
        (PASS, COMPLETE, A1, A2),
        (GOAL, GOAL, A2, A1),
        (SHOT, ON_TARGET, A2, None),
    ]
    assert not found.events[2].seen
    counts = count_events(found.events)
    assert counts[A2].goals == 1 and counts[A2].shots_on == 1 and counts[A1].assists == 1
    assert counts[A1].passes_complete == 1 and counts[KEEPER_LEFT].passes_complete == 1


def test_ball_lost_at_the_feet_is_a_tackle_far_away_a_missed_pass() -> None:
    spots = {**SPOTS, B1: (1, (21.5, 15.0))}  # an opponent right next to A1
    a1, b1 = spots[A1][1], spots[B1][1]
    ball = _ball([(0.0, a1), (1.0, a1), (1.3, b1), (2.5, b1)])
    found = detect_events(_players(3.0, spots), ball, PITCH)
    assert [(e.kind, e.player, e.other) for e in found.events] == [(TACKLE, B1, A1)]
    counts = count_events(found.events)
    assert counts[B1].tackles == 1 and counts[A1].dispossessed == 1

    far = {**SPOTS, B1: (1, (32.0, 22.0))}
    ball = _ball([(0.0, a1), (1.0, a1), (2.0, far[B1][1]), (3.0, far[B1][1])])
    found = detect_events(_players(3.0, far), ball, PITCH)
    assert [(e.kind, e.outcome, e.player, e.other) for e in found.events] == [
        (PASS, MISSED, A1, B1)
    ]


def test_review_drops_changes_and_adds_events() -> None:
    events = [Event(10.0, PASS, COMPLETE, A1, 0, A2), Event(12.0, TACKLE, "won", B1, 1, A2)]
    review = {
        "drop": [event_key(events[1])],
        "set": {event_key(events[0]): {"outcome": MISSED, "other": B1}},
        "add": [{"time_s": 15.0, "kind": SHOT, "outcome": ON_TARGET, "player": A2, "team": 0}],
    }
    out = apply_review(events, review)
    assert [(e.kind, e.outcome, e.player, e.other) for e in out] == [
        (PASS, MISSED, A1, B1),
        (SHOT, ON_TARGET, A2, None),
    ]


def test_a_save_is_a_shot_on_target_and_a_ball_over_the_end_line_one_off_target() -> None:
    a2, keeper, b1 = SPOTS[A2][1], SPOTS[KEEPER_RIGHT][1], SPOTS[B1][1]
    # The keeper stops it and rolls it out to B1 (which is how it is known as B's keeper).
    saved = _ball([(0.0, a2), (1.0, a2), (1.6, keeper), (3.0, keeper), (4.0, b1), (5.0, b1)])
    found = detect_events(_players(5.0, SPOTS), saved, PITCH)
    assert [(e.kind, e.outcome, e.player) for e in found.events] == [
        (SHOT, ON_TARGET, A2),
        (PASS, COMPLETE, KEEPER_RIGHT),
    ]

    # A's keeper rolls it to A2 first: that is how the sides are known.
    k = SPOTS[KEEPER_LEFT][1]
    start = [(0.0, k), (1.0, k), (2.0, a2), (3.0, a2)]
    wide = _ball([*start, (3.8, (52.0, 24.0)), (4.0, (53.0, 25.0))])
    found = detect_events(_players(4.0, SPOTS), wide, PITCH)
    assert [(e.kind, e.outcome, e.player) for e in found.events] == [
        (PASS, COMPLETE, KEEPER_LEFT),
        (SHOT, OFF_TARGET, A2),
    ]

    # Out over the touchline, not the end line: no shot.
    out = _ball([*start, (3.8, (45.0, 31.0)), (4.0, (46.0, 32.0))])
    found = detect_events(_players(4.0, SPOTS), out, PITCH)
    assert all(e.kind != SHOT for e in found.events)


def test_a_goal_after_the_other_team_last_had_the_ball_has_no_scorer() -> None:
    b1, centre = (36.0, 15.0), (25.0, 15.0)
    spots = {**SPOTS, B1: (1, b1), B2: (1, centre)}
    play = _ball([(0.0, b1), (1.0, b1), (1.5, (40.0, 15.0))])  # B1 loses it; then unseen
    net = _ball([(4.0, (50.5, 15.0)), (5.0, (47.0, 15.0))])  # seen in the net, fetched
    kick_off = _ball([(10.0, centre), (14.0, centre), (15.0, (25.0, 5.0))])
    ball = TrackTable({c: np.concatenate([play[c], net[c], kick_off[c]]) for c in play.columns})
    found = detect_events(_players(16.0, spots), ball, PITCH)
    goals = [e for e in found.events if e.kind == GOAL]
    assert [(g.player, g.team, g.time_s) for g in goals] == [(UNKNOWN, 0, 1.5)]
    assert UNKNOWN not in count_events(found.events)


def test_renumber_puts_a_video_on_the_day_and_unknown_stays_unknown() -> None:
    events = [Event(10.0, GOAL, GOAL, A2, 0, A1), Event(20.0, GOAL, GOAL, UNKNOWN, 1)]
    out = renumber(events, {A1: 101, A2: 102}, {0: 1, 1: 0}, 500.0)
    assert [(e.time_s, e.player, e.team, e.other) for e in out] == [
        (510.0, 102, 1, 101),
        (520.0, UNKNOWN, 0, None),
    ]
    assert team_goals(out) == {1: 1, 0: 1}


def _goal_then(kick_off: TrackTable) -> list[Event]:
    """B1 loses the ball, which goes into the right goal unseen; then `kick_off`."""
    b1, centre = (36.0, 15.0), (25.0, 15.0)
    spots = {**SPOTS, B1: (1, b1), B2: (1, centre)}
    play = _ball([(0.0, b1), (1.0, b1), (1.5, (40.0, 15.0))])
    net = _ball([(4.0, (50.5, 15.0)), (5.0, (47.0, 15.0))])
    ball = TrackTable({c: np.concatenate([play[c], net[c], kick_off[c]]) for c in play.columns})
    found = detect_events(_players(30.0, spots), ball, PITCH)
    return [e for e in found.events if e.kind == GOAL]


def test_a_ball_dribbled_across_the_spot_is_no_kick_off_and_two_rests_one_goal() -> None:
    dribble = _ball([(10.0, (23.6, 15.0)), (13.0, (26.4, 15.0)), (14.0, (25.0, 5.0))])
    assert _goal_then(dribble) == []
    centre = (25.0, 15.0)
    twice = _ball([(10.0, centre), (14.0, centre)])
    again = _ball([(20.0, centre), (23.0, centre), (24.0, (25.0, 5.0))])
    both = TrackTable({c: np.concatenate([twice[c], again[c]]) for c in twice.columns})
    assert [g.time_s for g in _goal_then(both)] == [1.5]


def test_a_ball_lost_on_the_goal_line_and_carried_back_went_in_there() -> None:
    b1, centre = (36.0, 15.0), (25.0, 15.0)
    spots = {**SPOTS, B1: (1, b1), B2: (1, centre)}
    play = _ball([(0.0, b1), (1.0, b1), (1.5, (49.8, 15.0))])  # lost on the goal line
    # B's keeper picks it out; seen coming back toward the centre (away from A2 and B1),
    # lost, then set on the spot: the ball was carried back, not in play.
    keeper = SPOTS[KEEPER_RIGHT][1]
    back = _ball([(4.0, keeper), (4.5, keeper), (5.0, (45.0, 20.0)), (6.0, (40.0, 20.0))])
    kick_off = _ball([(8.0, (30.0, 20.0)), (9.0, centre), (12.0, centre), (13.0, (25.0, 5.0))])
    ball = TrackTable({c: np.concatenate([play[c], back[c], kick_off[c]]) for c in play.columns})
    found = detect_events(_players(15.0, spots), ball, PITCH)
    goals = [e for e in found.events if e.kind == GOAL]
    assert [(g.player, g.team, g.time_s) for g in goals] == [(UNKNOWN, 0, 1.5)]


def _skeletons(ball: TrackTable, spots: dict[int, tuple[int, tuple[float, float]]]) -> Poses:
    """A standing skeleton for each player in every ball frame: 60px tall, ankles at their
    spot (image pixels = metres x 10, as the ball's in `_touch_ball`)."""
    rows = [(f, p, xy) for f in ball["frame"].astype(int) for p, (_, xy) in spots.items()]
    kp = np.zeros((len(rows), N_KEYPOINTS, 2))
    box = np.zeros((len(rows), 4))
    for i, (_, _, (x, y)) in enumerate(rows):
        kp[i, list(ANKLES)] = (10 * x, 10 * y)
        box[i] = (10 * x - 10, 10 * y - 60, 10 * x + 10, 10 * y)
    return Poses(
        "v",
        FPS,
        np.array([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        box,
        kp,
        np.ones((len(rows), N_KEYPOINTS)),
    )


def _touch_ball(legs: list[tuple[float, tuple[float, float]]]) -> TrackTable:
    ball = _ball(legs)
    return TrackTable({**ball.columns, "x_px": ball["x_m"] * 10, "y_px": ball["y_m"] * 10})


def test_a_ball_rolling_past_a_player_is_not_their_touch() -> None:
    # A1 passes to A2 along y = 15; it rolls past B1, half a metre off its line, at 10 m/s
    spots = {A1: (0, (20.0, 15.0)), B1: (1, (30.0, 15.5)), A2: (0, (40.0, 15.0))}
    ball = _touch_ball(
        [(0.0, (20.0, 15.0)), (1.0, (20.0, 15.0)), (3.0, (40.0, 15.0)), (4.0, (40.0, 15.0))]
    )
    players = _players(4.0, spots)
    by_distance = [p.player for p in possessions(players, ball, EventConfig())]
    assert by_distance == [A1, B1, A2]  # within control_m of B1 for 0.2s
    by_touch = possessions(players, ball, EventConfig(), _skeletons(ball, spots))
    assert [p.player for p in by_touch] == [A1, A2]


def test_a_player_with_no_skeleton_falls_back_to_distance() -> None:
    # B1 stops the ball, but its box was lost: no skeleton, only a filled track
    spots = {A1: (0, (20.0, 15.0)), B1: (1, (30.0, 15.5))}
    ball = _touch_ball(
        [(0.0, (20.0, 15.0)), (1.0, (20.0, 15.0)), (2.0, (30.0, 15.0)), (3.0, (30.0, 15.0))]
    )
    poses = _skeletons(ball, {A1: spots[A1]})
    got = possessions(_players(3.0, spots), ball, EventConfig(), poses)
    assert [(p.player, p.team) for p in got] == [(A1, 0), (B1, 1)]


def test_a_foot_put_in_while_pressing_is_not_a_possession() -> None:
    def held(player: int, team: int, t0: float, t1: float) -> Possession:
        return Possession(player, team, t0, t1, np.array([20.0, 15.0]), np.array([20.0, 15.0]))

    # B1 presses A1: one touch at the ball, then A1 has it again 0.2s later
    got = _drop_presses(
        [held(A1, 0, 0.0, 1.0), held(B1, 1, 1.3, 1.3), held(A1, 0, 1.5, 3.0)], EventConfig()
    )
    assert [(p.player, p.start_s, p.end_s) for p in got] == [(A1, 0.0, 3.0)]
    # a lone touch to a teammate is a one-touch pass: kept
    kept = [held(A1, 0, 0.0, 1.0), held(B1, 1, 1.3, 1.3), held(B2, 1, 1.5, 3.0)]
    assert len(_drop_presses(kept, EventConfig())) == 3


def test_a_touch_while_the_ball_is_hidden_at_the_foot() -> None:
    # The ball rolls to A1, is hidden behind their leg for a second (filled), and leaves
    # at a right angle: A1 touched it, though never seen at their foot.
    spots = {A1: (0, (20.0, 15.0))}
    ball = _touch_ball(
        [(0.0, (10.0, 15.0)), (1.0, (20.0, 15.0)), (2.0, (20.0, 15.0)), (3.0, (20.0, 25.0))]
    )
    hidden = (ball["time_s"] > 0.95) & (ball["time_s"] < 2.05)
    ball = TrackTable({**ball.columns, "filled": hidden.astype(float)})
    got = possessions(_players(3.0, spots), ball, EventConfig(), _skeletons(ball, spots))
    assert [p.player for p in got] == [A1]


def test_a_ball_kicked_away_fast_from_near_the_own_goal_is_a_clearance() -> None:
    spots = {KEEPER_LEFT: (-1, (2.0, 15.0)), A1: (0, (6.0, 15.0)), B1: (1, (26.0, 25.0))}
    ball = _ball(
        [
            (0.0, (2.0, 15.0)),
            (1.0, (2.0, 15.0)),  # the left keeper rolls it to A1 ...
            (2.0, (6.0, 15.0)),
            (3.0, (6.0, 15.0)),  # ... who kicks it away, 15 m/s, to B1
            (4.5, (26.0, 25.0)),
            (5.5, (26.0, 25.0)),
        ]
    )
    found = detect_events(_players(5.5, spots), ball, PITCH)
    got = [(e.kind, e.player) for e in found.events]
    assert got == [(PASS, KEEPER_LEFT), (CLEARANCE, A1)]
