"""Printable ranking of the players: distance covered and high-speed running.

Every table carries the minutes each player was on the pitch, so a substitute's few
minutes are not read as a poor performance. Vietnamese names need a TrueType font with
those glyphs (ReportLab's built-in fonts have none): the first one found in
`FONT_CANDIDATES` is used.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from pitch_eye.analytics.events import EventCounts
from pitch_eye.analytics.names import Names
from pitch_eye.analytics.stats import PlayerStats
from pitch_eye.viz.annotate import Color

FONT_CANDIDATES: tuple[tuple[Path, Path | None], ...] = (
    # (regular, bold)
    (
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ),
    (Path("/Library/Fonts/Arial Unicode.ttf"), None),
    (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ),
    (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
)
HIGH_SPEED_ZONES = ("high_speed", "sprinting")  # >= 19.8 km/h


def _register_fonts() -> tuple[str, str]:
    for regular, bold in FONT_CANDIDATES:
        if regular.is_file():
            pdfmetrics.registerFont(TTFont("VN", str(regular)))
            if bold is not None and bold.is_file():
                pdfmetrics.registerFont(TTFont("VN-Bold", str(bold)))
                return "VN", "VN-Bold"
            return "VN", "VN"
    raise RuntimeError(
        "No font with Vietnamese glyphs found; install DejaVu Sans or Arial "
        f"(looked for: {', '.join(str(r) for r, _ in FONT_CANDIDATES)})"
    )


def mmss(seconds: float) -> str:
    total = round(seconds)
    return f"{total // 60}:{total % 60:02d}"


def high_speed_m(s: PlayerStats) -> float:
    return sum(s.zone_distance_m[z] for z in HIGH_SPEED_ZONES)


def write_ranking_pdf(
    path: Path,
    stats: Sequence[PlayerStats],
    names: Names,
    team_labels: dict[int, str],
    team_colors: dict[int, Color],
    *,
    title: str = "Thống kê trận đấu",
    subtitle: str = "",
    events: dict[int, EventCounts] | None = None,
    score: str = "",
) -> None:
    regular, bold = _register_fonts()
    base = ParagraphStyle("base", fontName=regular, fontSize=9.5, leading=13)
    h1 = ParagraphStyle("h1", parent=base, fontName=bold, fontSize=18, leading=24)
    h2 = ParagraphStyle("h2", parent=base, fontName=bold, fontSize=13, leading=18, spaceBefore=8)
    note = ParagraphStyle("note", parent=base, fontSize=8.5, textColor=colors.HexColor("#555555"))

    def team_name(team: int) -> str:
        return names.team(team, team_labels.get(team, str(team)))

    def minutes(s: PlayerStats) -> str:
        return mmss(s.time_on_pitch_s)

    by_distance = sorted(stats, key=lambda s: (-s.distance_m, s.player))
    distance_rows = [
        [
            str(i),
            names.player(s.player, s.team),
            team_name(s.team),
            minutes(s),
            f"{s.distance_m:.0f}",
            f"{s.meters_per_minute:.0f}",
        ]
        for i, s in enumerate(by_distance, 1)
    ]
    by_speed = sorted(stats, key=lambda s: (-high_speed_m(s), -s.top_speed_mps, s.player))
    speed_rows = [
        [
            str(i),
            names.player(s.player, s.team),
            team_name(s.team),
            minutes(s),
            f"{high_speed_m(s):.0f}",
            str(s.high_speed_runs),
            f"{s.top_speed_kmh:.1f}",
        ]
        for i, s in enumerate(by_speed, 1)
    ]

    story: list[Flowable] = [Paragraph(title, h1)]
    if subtitle:
        story.append(Paragraph(subtitle, note))
    if score:
        story.append(Paragraph(score, h2))
    story += [
        Spacer(1, 4 * mm),
        Paragraph("1. Quãng đường di chuyển", h2),
        _table(
            ["#", "Cầu thủ", "Đội", "Phút thi đấu", "Quãng đường (m)", "m / phút"],
            distance_rows,
            [s.team for s in by_distance],
            team_colors,
            regular,
            bold,
            widths=[10, 56, 26, 28, 36, 22],
        ),
        Spacer(1, 3 * mm),
        Paragraph("2. Chạy tốc độ cao (từ 19.8 km/h)", h2),
        _table(
            [
                "#",
                "Cầu thủ",
                "Đội",
                "Phút thi đấu",
                "Quãng đường tốc độ cao (m)",
                "Số pha (≥ 1s)",
                "Tốc độ max (km/h)",
            ],
            speed_rows,
            [s.team for s in by_speed],
            team_colors,
            regular,
            bold,
            widths=[10, 44, 18, 22, 36, 22, 26],
        ),
    ]
    if events is not None:
        story += _ball_section(stats, events, names, team_name, team_colors, regular, bold, h2)
    story += [
        Spacer(1, 4 * mm),
        Paragraph(
            "Phút thi đấu (phút:giây): thời gian cầu thủ có mặt trên sân trong đoạn video. "
            "Quãng đường tính "
            "trên đường đi đã làm mượt; lúc camera không thấy cầu thủ, vị trí được suy ra nên "
            "quãng đường đoạn đó có thể bị tính thiếu, không bị tính thừa. Tốc độ cao: từ "
            "19.8 km/h (5.5 m/s); một pha phải giữ tốc độ đó ít nhất 1 giây. Tốc độ max: tốc độ "
            "trung bình tốt nhất trong 1 giây, trên đoạn camera thấy rõ cầu thủ.",
            note,
        ),
    ]
    if events is not None:
        story.append(
            Paragraph(
                "Bàn thắng suy ra từ lần giao bóng giữa sân sau đó; khung thành bên phải nằm "
                "ngoài hình nên bàn ở đó không thấy bóng vào. Chuyền, sút, tắc bóng do máy đếm "
                "từ đường đi của bóng, đã kiểm tra theo mẫu, có thể sai vài pha. Sút trúng gồm "
                "bàn thắng và pha thủ môn bắt được.",
                note,
            )
        )
    story += [
        Paragraph(f"Tạo bởi pitch-eye ngày {date.today():%d/%m/%Y}.", note),
    ]
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=title,
    )
    doc.build(story)


def _ball_section(
    stats: Sequence[PlayerStats],
    events: dict[int, EventCounts],
    names: Names,
    team_name: Callable[[int], str],
    team_colors: dict[int, Color],
    regular: str,
    bold: str,
    h2: ParagraphStyle,
) -> list[Flowable]:
    def counts(s: PlayerStats) -> EventCounts:
        return events.get(s.player, EventCounts())

    ranked = sorted(
        stats,
        key=lambda s: (
            -counts(s).goals,
            -counts(s).assists,
            -counts(s).passes_complete,
            -counts(s).tackles,
            s.player,
        ),
    )
    rows = []
    for i, s in enumerate(ranked, 1):
        c = counts(s)
        rows.append(
            [
                str(i),
                names.player(s.player, s.team),
                team_name(s.team),
                mmss(s.time_on_pitch_s),
                str(c.goals),
                str(c.assists),
                f"{c.passes_complete}/{c.passes_complete + c.passes_missed}",
                f"{c.shots_on}/{c.shots_on + c.shots_off}",
                str(c.tackles),
                str(c.dispossessed),
            ]
        )
    return [
        Spacer(1, 3 * mm),
        Paragraph("3. Bàn thắng, kiến tạo, chuyền, sút, tắc bóng, bị cướp bóng", h2),
        _table(
            [
                "#",
                "Cầu thủ",
                "Đội",
                "Phút thi đấu",
                "Bàn",
                "Kiến tạo",
                "Chuyền chuẩn / tổng",
                "Sút trúng / tổng",
                "Tắc bóng",
                "Bị cướp bóng",
            ],
            rows,
            [s.team for s in ranked],
            team_colors,
            regular,
            bold,
            widths=[10, 38, 16, 20, 12, 16, 22, 18, 14, 14],
        ),
    ]


def _table(
    header: list[str],
    rows: list[list[str]],
    teams: list[int],
    team_colors: dict[int, Color],
    regular: str,
    bold: str,
    *,
    widths: list[float],
) -> Table:
    head_style = ParagraphStyle("th", fontName=bold, fontSize=8.5, leading=10.5)
    data: list[list[object]] = [[Paragraph(h, head_style) for h in header]]
    data.extend(list(row) for row in rows)
    table = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    style: list[tuple[Any, ...]] = [
        ("FONTNAME", (0, 1), (-1, -1), regular),
        ("FONTSIZE", (0, 1), (-1, -1), 9.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (3, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 1), (0, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#999999")),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#DDDDDD")),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]
    for i, team in enumerate(teams, 1):
        bgr = team_colors.get(team)
        if bgr is not None:  # a slim bar in the team's bib colour
            rgb = colors.Color(bgr[2] / 255, bgr[1] / 255, bgr[0] / 255)
            style.append(("LINEBEFORE", (1, i), (1, i), 3, rgb))
    table.setStyle(TableStyle(style))
    return table
