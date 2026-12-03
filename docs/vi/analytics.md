# Phân tích (analytics)

[English](../en/analytics.md) | Tiếng Việt

`pitch-eye analyze` đọc `tracks_clean.csv` (sau `clean`) của phiên (`outputs/<ngày>/<tên video>/`) và ghi vào `analysis/` trong phiên:

```bash
uv run pitch-eye analyze                     # phiên gần nhất; -s 20261011/GX043492 để chọn phiên khác
open outputs/<ngày>/<tên video>/analysis/report.html   # báo cáo: bảng cầu thủ, heatmap, đội hình
open outputs/<ngày>/<tên video>/analysis/ranking.pdf   # bảng xếp hạng in được
```

## Tên cầu thủ (`--names`, mặc định `names.json` trong phiên)
ID sau `clean` là số. Người xem trận gán tên trong một file JSON, **không bao giờ commit** (tên người thật; `outputs/` đã gitignore):

```json
{"teams": {"0": "Đỏ", "1": "Vàng"}, "players": {"1": "...", "3": "..."}}
```

Tên đội cần ghi ở đây vì camera đọc màu bib theo ánh sáng: bib đỏ ở video mẫu ra "orange". ID không có tên giữ số (`#7`); thủ môn chưa có tên ghi `#9 (thủ môn)`. ID thay đổi mỗi lần chạy lại `clean` với luật khác, nên phải kiểm tra lại file tên sau mỗi lần như vậy.

```mermaid
flowchart LR
    A[tracks_clean.csv<br/>vị trí đã làm mượt, speed_mps, filled] --> B[stats.py<br/>quãng đường, tốc độ, vùng tốc độ]
    A --> C[heatmap.py<br/>giây trên mỗi ô 0.5m]
    A --> D[shape.py<br/>vị trí trung bình, dài/rộng đội hình]
    B & C & D --> E[report.py<br/>players.csv, analysis.json, team_shape.csv, PNG, report.html]
```

| File | Nội dung |
|---|---|
| `players.csv` | mỗi cầu thủ: thời gian trên sân, quãng đường, m/phút, tốc độ max, quãng đường theo vùng tốc độ, số pha tốc độ cao / nước rút, tỉ lệ được detect, phần quãng đường ước lượng |
| `analysis.json` | như trên + đội hình (trung vị) + cấu hình đã dùng |
| `team_shape.csv` | mỗi giây, mỗi đội: trọng tâm, độ dài, độ rộng đội hình |
| `heatmaps/player_<id>.png`, `heatmaps/team_<n>.png` | heatmap |
| `positions_team_<n>.png` | vị trí trung bình (kèm bán kính di chuyển) |
| `report.html` | gom tất cả, **chỉ lưu trên máy** (dữ liệu người thật, không publish) |
| `ranking.pdf` | một trang A4: xếp hạng theo quãng đường, và theo quãng đường chạy tốc độ cao (>= 19.8 km/h, kèm số pha và tốc độ max). Bảng nào cũng có phút thi đấu (phút:giây), để người vào thay vài giây không bị đọc là đá kém. Cần font TrueType có dấu tiếng Việt (Arial / DejaVu Sans, xem `pdf.py`) |

## Tổng hợp theo ngày (`pitch-eye day`, `day.py`)
Một ngày có thể có nhiều video (`outputs/<ngày>/<video>/`): các chương GoPro của một lần quay và các lần quay riêng. Khi ngày đó có từ hai video đã clean, mỗi lần `analyze` cũng ghi tổng của cả ngày vào `outputs/<ngày>/analysis/` (cùng các file: `players.csv`, `report.html`, `ranking.pdf`, heatmap); `uv run pitch-eye day 20261117` để ghi khi cần.

```mermaid
flowchart LR
  A[GX013494 tracks_clean + tên] --> C[một bảng trên một đồng hồ<br/>cách nhau 1s giữa hai video]
  B[GX023494 tracks_clean + tên] --> C
  C --> D[analyze: cùng các số đo] --> E[outputs/ngày/analysis]
```

- Video xếp theo thứ tự đá: file GoPro theo lần quay rồi chương (GX013494, GX023494, GX013495); file khác xếp sau theo tên.
- Một người một dòng: cùng tên ở nhiều video, hoặc ID được mang sang từ chương trước (`clean` ghi `carried_from`). ID chưa có tên của một video không liên quan thì để riêng (số bị trùng thì nhận ID mới): ID của các lần quay khác nhau không liên quan gì nhau.
- Đội đánh số theo video đầu tiên, ghép theo màu bib.
- Quãng đường và số phút là tổng các video, tốc độ max là lớn nhất trong các video; không có gì chạy qua khoảng giữa hai video. 20261117: tổng bằng đúng hai video cộng lại cho cả 16 người.

## Các số đo (`stats.py`)
- **Thời gian trên sân**: tổng các bước liên tục (hai hàng cách nhau <= 0.2s). Tính cả frame được điền (`filled` > 0): người đó vẫn đang đá.
- **Quãng đường**: tổng độ dài đường đi đã làm mượt. Phần đi qua frame không detect được ghi riêng (`inferred_distance_m`). Đường suy ra ngắn hơn đường thật, nên quãng đường bị tính **thiếu** chứ không thừa.
- **Vùng tốc độ** (ngưỡng thường dùng trong tracking bóng đá): đi bộ < 7.2 km/h, chạy chậm < 14.4, chạy < 19.8, tốc độ cao < 25.2, nước rút từ 25.2 km/h. Pha tốc độ cao / nước rút: giữ trên ngưỡng >= 1s.
- **Tốc độ max**: quãng đường tốt nhất trong **1 giây** chia 1s, chỉ trên đoạn có >= 80% frame detect được. Tốc độ tức thời từng frame không dùng được: ở video mẫu, đỉnh tức thời 31 km/h của cầu thủ 1 là gai do box bị mép ảnh cắt, trong khi 2 giây quanh đó chỉ đi 6.7m. Đo kiểu 1 giây cho 11–25 km/h, khớp với những pha chạy xem được trên video (cầu thủ 8 và 11 đi 12–13m trong 2s → 23–25 km/h).
- Track "chưa chắc" (`team = -3`, box ôm hai người) không có số liệu.

## Đội hình (`shape.py`)
Chỉ tính 6 người mặc bib của mỗi đội. Thủ môn không mặc bib nên chưa biết thuộc đội nào. Chỉ lấy frame có **đúng 6** người của đội trên bản đồ: lúc thay người có 7 thì bỏ. Độ dài / rộng đo giữa người thứ 2 và thứ 5 (theo trục), để một người dâng cao hay lùi sâu không kéo giãn cả đội hình. Vị trí trung bình chỉ vẽ người có >= 30s trên sân: vài giây của người vào thay cuối trận không nói lên vị trí.

## Video mẫu (2 phút)
Cầu thủ đá cả 2 phút: 151–239m, tức 70–112 m/phút. Thủ môn: 79–95m. Tốc độ max 13–25 km/h. Tỉ lệ được detect 62–100%: thấp nhất là cầu thủ đỏ 1 (62%), người hay chạy vào điểm mù dưới chân camera.

## Giới hạn
- Chưa biết đội nào giữ bóng: chưa tách đội hình khi tấn công / phòng ngự.
- Thủ môn chưa được gán đội (cần biết đội nào giữ khung thành nào; hai đội có đổi sân giữa hiệp không).
- Video 90 phút có đổi sân giữa hiệp: heatmap và vị trí trung bình nên tách theo hiệp.
