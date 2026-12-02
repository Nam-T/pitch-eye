"""Run every analysis on a cleaned track table and write the results to a folder.

Writes `players.csv`, `analysis.json`, `team_shape.csv` (per second), heatmaps per
player and per team, average positions per team, and `report.html` that shows them all.
The report is a local file: it describes real people, so it is not published anywhere.
"""

from __future__ import annotations

import csv
import dataclasses
import html
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from pitch_eye.analytics.heatmap import occupancy
from pitch_eye.analytics.names import Names
from pitch_eye.analytics.shape import TeamShape, average_positions, team_shape
from pitch_eye.analytics.stats import ZONE_NAMES, PlayerStats, StatsConfig, player_stats
from pitch_eye.calibration.pitch import PitchTemplate
from pitch_eye.tracking.table import TrackTable
from pitch_eye.tracking.teams import BIB_TEAMS, NO_TEAM
from pitch_eye.viz.annotate import Color
from pitch_eye.viz.plots import draw_average_positions, draw_heatmap


@dataclass(frozen=True, slots=True)
class TeamInfo:
    name: str  # e.g. "orange bib"
    color_bgr: Color


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    players: list[PlayerStats]
    shapes: dict[int, TeamShape]
    out_dir: Path


def analyze(
    table: TrackTable,
    template: PitchTemplate,
    teams: dict[int, TeamInfo],
    out_dir: Path,
    *,
    stats_config: StatsConfig | None = None,
    names: Names | None = None,
    log: Callable[[str], None] = print,
) -> AnalysisResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "heatmaps").mkdir(exist_ok=True)
    stats = player_stats(table, stats_config)
    shapes = {team: team_shape(table, team) for team in BIB_TEAMS}

    _write_players_csv(out_dir / "players.csv", stats)
    _write_shape_csv(out_dir / "team_shape.csv", shapes)
    colors = {t: info.color_bgr for t, info in teams.items()}
    players = table["player_track"].astype(np.int64)
    team_col = table["team"].astype(np.int64)
    for s in stats:
        heat = occupancy(table, players == s.player, template)
        _save(out_dir / "heatmaps" / f"player_{s.player}.png", draw_heatmap(heat, f"{s.player}"))
    for team, info in teams.items():
        heat = occupancy(table, team_col == team, template)
        _save(out_dir / "heatmaps" / f"team_{team}.png", draw_heatmap(heat, info.name))
    positions = average_positions(table)
    for team, info in teams.items():
        mine = [p for p in positions if p.team == team]
        _save(
            out_dir / f"positions_team_{team}.png",
            draw_average_positions(mine, template, colors, f"{info.name}: average positions"),
        )
    summary = {
        "players": [_player_dict(s) for s in stats],
        "teams": {
            str(t): {"name": info.name, "shape": shapes[t].summary()} for t, info in teams.items()
        },
        "stats_config": dataclasses.asdict(stats_config or StatsConfig()),
    }
    (out_dir / "analysis.json").write_text(json.dumps(summary, indent=2))
    _write_report(out_dir / "report.html", stats, shapes, teams, names or Names())
    log(f"Wrote {len(stats)} players' stats, heatmaps and report.html to {out_dir}")
    return AnalysisResult(stats, shapes, out_dir)


def _save(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def _player_dict(s: PlayerStats) -> dict[str, object]:
    d = dataclasses.asdict(s)
    d["top_speed_kmh"] = s.top_speed_kmh
    return d


def _write_players_csv(path: Path, stats: list[PlayerStats]) -> None:
    header = [
        "player",
        "team",
        "time_on_pitch_s",
        "detected_share",
        "distance_m",
        "inferred_distance_m",
        "meters_per_minute",
        "top_speed_kmh",
        *(f"{z}_m" for z in ZONE_NAMES),
        "high_speed_runs",
        "sprints",
    ]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for s in stats:
            w.writerow(
                [
                    s.player,
                    s.team,
                    f"{s.time_on_pitch_s:.1f}",
                    f"{s.detected_share:.3f}",
                    f"{s.distance_m:.1f}",
                    f"{s.inferred_distance_m:.1f}",
                    f"{s.meters_per_minute:.1f}",
                    f"{s.top_speed_kmh:.1f}",
                    *(f"{s.zone_distance_m[z]:.1f}" for z in ZONE_NAMES),
                    s.high_speed_runs,
                    s.sprints,
                ]
            )


def _write_shape_csv(path: Path, shapes: dict[int, TeamShape]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["second", "team", "centroid_x_m", "centroid_y_m", "length_m", "width_m"])
        for team, shape in shapes.items():
            if len(shape.time_s) == 0:
                continue
            seconds = np.floor(shape.time_s).astype(np.int64)
            for sec in np.unique(seconds):
                m = seconds == sec
                w.writerow(
                    [
                        int(sec),
                        team,
                        f"{shape.centroid[m, 0].mean():.2f}",
                        f"{shape.centroid[m, 1].mean():.2f}",
                        f"{shape.length_m[m].mean():.2f}",
                        f"{shape.width_m[m].mean():.2f}",
                    ]
                )


def _team_label(team: int, teams: dict[int, TeamInfo]) -> str:
    if team == NO_TEAM:
        return "keeper (no bib)"
    return teams[team].name if team in teams else str(team)


def _write_report(
    path: Path,
    stats: list[PlayerStats],
    shapes: dict[int, TeamShape],
    teams: dict[int, TeamInfo],
    names: Names,
) -> None:
    def cell(v: object) -> str:
        return f"<td>{html.escape(str(v))}</td>"

    rows = []
    for s in stats:
        estimated = s.inferred_distance_m / s.distance_m if s.distance_m else 0.0
        rows.append(
            "<tr>"
            + cell(names.player(s.player, s.team))
            + cell(names.team(s.team, _team_label(s.team, teams)))
            + cell(f"{s.time_on_pitch_s / 60:.1f}")
            + cell(f"{s.distance_m:.0f}")
            + cell(f"{s.meters_per_minute:.0f}")
            + cell(f"{s.top_speed_kmh:.1f}")
            + "".join(cell(f"{s.zone_distance_m[z]:.0f}") for z in ZONE_NAMES)
            + cell(s.high_speed_runs)
            + cell(s.sprints)
            + cell(f"{s.detected_share:.0%}")
            + cell(f"{estimated:.0%}")
            + f'<td><img src="heatmaps/player_{s.player}.png" width="200"></td>'
            + "</tr>"
        )
    shape_rows = "".join(
        "<tr>"
        + cell(teams[t].name)
        + "".join(
            cell(f"{shapes[t].summary().get(k, float('nan')):.1f}")
            for k in ("length_m", "width_m", "centroid_x_m")
        )
        + "</tr>"
        for t in teams
        if t in shapes
    )
    team_imgs = "".join(
        f'<figure><img src="heatmaps/team_{t}.png" width="480">'
        f'<img src="positions_team_{t}.png" width="480">'
        f"<figcaption>{html.escape(info.name)}</figcaption></figure>"
        for t, info in teams.items()
    )
    zone_heads = "".join(f"<th>{z} (m)</th>" for z in ZONE_NAMES)
    path.write_text(
        f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>pitch-eye analysis</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; color: #1d1d1f; }}
table {{ border-collapse: collapse; margin: 12px 0 28px; font-size: 14px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 6px 10px; text-align: right; }}
th {{ background: #f4f4f4; position: sticky; top: 0; }}
figure {{ display: inline-block; margin: 0 16px 16px 0; }}
.note {{ color: #555; max-width: 900px; }}
</style></head><body>
<h1>Phân tích trận</h1>
<p class="note">Tốc độ theo vùng: đi bộ &lt; 7.2 km/h, chạy chậm &lt; 14.4, chạy &lt; 19.8,
tốc độ cao &lt; 25.2, nước rút từ 25.2 km/h. "Phát hiện" là tỉ lệ thời gian cầu thủ thật sự
được detect; "ước lượng" là phần quãng đường đi qua đoạn không detect được (vị trí suy ra,
tính thiếu chứ không thừa). Tốc độ cao nhất là tốc độ trung bình tốt nhất trong 1 giây,
chỉ tính trên đoạn có ít nhất 80% frame detect được.</p>
<h2>Cầu thủ</h2>
<table><tr><th>Cầu thủ</th><th>Đội</th><th>Phút trên sân</th><th>Quãng đường (m)</th>
<th>m/phút</th><th>Tốc độ max (km/h)</th>{zone_heads}<th>Pha tốc độ cao</th>
<th>Nước rút</th><th>Phát hiện</th><th>Ước lượng</th><th>Heatmap</th></tr>
{"".join(rows)}</table>
<h2>Đội hình (trung vị)</h2>
<table><tr><th>Đội</th><th>Dài (m)</th><th>Rộng (m)</th><th>Trọng tâm x (m)</th></tr>
{shape_rows}</table>
{team_imgs}
</body></html>
"""
    )
