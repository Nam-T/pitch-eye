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

## Bóng và sự kiện trận (`detect-ball`, `pose`, `events`)

```bash
uv run pitch-eye detect-ball        # YOLO box "sports ball", confidence thấp (~35 phút / video 9 phút) -> balls.npz
uv run pitch-eye pose               # khung xương cầu thủ gần bóng (~7 phút / video 9 phút) -> poses.npz
uv run pitch-eye events             # đường bóng -> ball.csv; chuyền, sút, bàn, tắc bóng -> events.csv
uv run pitch-eye render             # có ball.csv thì vẽ cả bóng
uv run pitch-eye analyze            # thêm tỉ số, bàn thắng và số liệu từng người vào report.html / ranking.pdf
```

```mermaid
flowchart LR
  A[balls.npz: mọi box giống bóng] --> B[bỏ vật đứng yên, box sai cỡ, box trên áo]
  P[poses.npz: khung xương gần bóng] --> B
  B --> C[đường bóng: chuỗi ứng viên tốt nhất qua các frame]
  C --> D[giữ bóng: chạm ở cổ chân, không có thì theo khoảng cách]
  P --> D
  D --> E[chuyền / sút / tắc bóng: ai có bóng tiếp theo]
  C --> F[giao bóng: bóng nằm yên ở chấm giữa sân]
  F --> G[bàn thắng: lần cuối bóng khuất gần khung thành trước đó]
  E --> H[events.csv]
  G --> H
  H --> I[events_review.json: sửa sau khi xem video]
  I --> J[analyze / day]
```

**Đường bóng** (`tracking/ball.py`). YOLO gọi cả giày, đầu, cọc là bóng, nên giữ mọi ứng viên (confidence ≥ 0.05) rồi chọn đường đi theo cách ứng viên di chuyển: vật nằm cùng một ô 0.5m từ 10s trở lên không phải bóng; box to hoặc nhỏ hơn nhiều so với cỡ bóng ở vị trí đó cũng không (bóng thật to gấp 1.3–2.2 lần cỡ dự kiến do nhòe chuyển động, giữ khoảng 0.9–3.5); box nằm ở 70% phía trên box cầu thủ là trên áo, trừ khi khung xương cho thấy nó cách cổ chân dưới 0.3 lần chiều cao người và gần cổ chân hơn cổ tay, hông (cầu thủ sát camera dẫn bóng thì bóng nằm cao trong box của họ: không có bước này bóng dưới chân người dẫn bị mất ~3s). Đường bóng là chuỗi rẻ nhất qua các ứng viên còn lại (tính phí theo mét di chuyển, theo frame không có bóng, theo cú nhảy), khoảng trống đến 0.5s được nội suy (`filled` = 1).

**Khung xương** (`detection/pose.py`, `pitch-eye pose`). YOLO-pose (`weights/yolo26m-pose.pt`, 17 điểm khớp COCO) chạy trên ảnh cắt (có lề) của từng cầu thủ đang được track trong vòng 5m quanh bóng, 320px mỗi ảnh: cầu thủ ở xa quá nhỏ để chạy pose trên cả khung 4K. Cần chạy `detect-ball` và `clean` trước.

**Chạm bóng.** Có `poses.npz` (`events` tự dùng nếu có) thì cầu thủ có bóng khi họ chạm bóng, xét trên ảnh chứ không trên mặt sân: cổ chân cách bóng dưới 0.3 lần chiều cao người, và bóng chậm lại (< 0.1 lần chiều cao người mỗi frame, trong 4 frame trước hoặc sau) hoặc đổi hướng ngay đó. Bóng bay bổng bị chiếu ra xa phía sau người đứng bên dưới, bóng lăn qua cách người trong 1.2m không phải là chạm; cách đo khoảng cách đọc cả hai thành giữ bóng. Chuyền một chạm vẫn được tính (không cần thời gian tối thiểu). Lúc bóng bị che một chút (thường sau cái chân đang đá: thủ môn phá bóng), dùng vị trí nội suy và vận tốc bóng hai bên khoảng bị che. Cầu thủ gần bóng mà không có khung xương ở frame đó (mất box) thì quay về đo khoảng cách, khi đó cần giữ 0.15s như cách cũ. Cú chạm lẻ của người đang áp sát, mà trong 0.6s sau đối thủ lại có bóng, không tính là có bóng: đối thủ vẫn giữ được bóng. Đội của thủ môn vẫn tính theo khoảng cách: thủ môn giữ bóng bằng tay, không phải ở chân.

```mermaid
flowchart LR
  A[một frame bóng] --> B{cổ chân cách bóng < 0.3 chiều cao người?}
  B -- có --> C{bóng chậm lại hoặc đổi hướng?}
  C -- có --> T[chạm: người đó]
  C -- không --> N[bóng lăn qua: không ai]
  B -- không --> D{người gần nhất trong 1.2m không có khung xương?}
  D -- có --> T2[người đó, theo khoảng cách]
  D -- không --> N
```

**Sự kiện** (`analytics/events.py`). Không có khung xương thì cầu thủ có bóng khi bóng cách chân họ trong 1.2m, từ 0.15s trở lên. Giữa hai lần giữ bóng:

| Bóng đi | Sự kiện |
|---|---|
| tới đồng đội | chuyền chuẩn |
| từ trong 22m trước khung thành đối phương: bay nhanh về phía khung, hoặc tới thủ môn đội đó (cứu thua), hoặc ra qua đường biên ngang bên đó trong 2.5s | sút (trúng đích: bàn thắng hoặc thủ môn bắt; trượt: chệch khung) |
| tới đối thủ cách từ 3m, hoặc ra ngoài sân | chuyền trượt |
| tới đối thủ cách dưới 3m | đối thủ tắc bóng thành công, người mất bóng được tính một lần bị cướp bóng (cột "Bị cướp bóng" trong báo cáo; giành qua lại trong 0.6s: một pha tranh chấp) |
| không tới đồng đội, sút đi nhanh (≥ 8 m/s) từ trong 10m trước khung thành nhà | phá bóng, không phải chuyền trượt |
| không tới đồng đội, từ một cú chạm lẻ (có khung xương: chưa khống chế bóng) | không tính: chặn bóng, chọc bóng, đánh đầu |

Thủ môn không mặc bib: mỗi người vào đội mà họ phát bóng cho nhiều hơn (hai thủ môn thì ở hai đội khác nhau).

**Bàn thắng.** Khung thành phải (x = 50) nằm ngoài mép phải khung hình: bàn ở đó không bao giờ thấy bóng vào. Bàn thắng được suy ra từ giao bóng: bóng nằm ≥ 2s ở chấm giữa sân, trong đó đứng yên (trong 0.5 m) ≥ 1.5s, không phải đầu video, nghĩa là đội giao bóng vừa thủng lưới (bóng được dẫn chậm qua chấm giữa sân không phải giao bóng; hai lần bóng nằm trước cùng một quả giao bóng chỉ tính một bàn). Bóng vào lưới lúc nó khuất lần cuối (≥ 1.5s) gần khung thành đó trước lần giao bóng; nếu giữa hai lần khuất bóng chỉ được thấy cạnh lưới thì đó là lúc nhặt bóng, lần khuất trước mới là bàn thắng. Tương tự, bóng khuất ngay ở vạch vôi khung thành (≤ 1 m) rồi chỉ được thấy đi ra xa khung, đội ghi bàn không chạm bóng, là bóng được mang về giữa sân: lần khuất đó là bàn thắng, không lùi thêm. Người ghi bàn là người cuối cùng có bóng trước đó, nếu thuộc đội ghi bàn; nếu đội kia chạm bóng cuối thì không ghi tên (`player = -1`, "không rõ" trong báo cáo). Kiến tạo là đồng đội chuyền bóng mở đầu lần giữ bóng của người ghi. Chuyền và tắc bóng từ lúc bàn thắng đến lúc giao bóng bị bỏ (bóng chết). `seen` cho biết có thấy bóng vào lưới không.

**Kiểm tra.** Mỗi sự kiện có khóa (`"83.4 pass 480"`: thời gian, loại, cầu thủ). Sau khi xem video, ghi phần sửa vào `events_review.json` trong phiên:

```json
{"drop": ["83.4 pass 480"],
 "set": {"287.8 goal -1": {"player": 803}},
 "add": [{"time_s": 301.0, "kind": "shot", "outcome": "off_target", "player": 234, "team": 0}]}
```

`analyze` và `day` đọc sự kiện đã sửa; khóa không khớp sự kiện nào thì báo lỗi, không lặng lẽ bỏ qua.

**Độ chính xác.** Chạm bóng so với khoảng cách, chương 4 ngày 20261117, năm đoạn (34–42s, 95–103s, 109–117s, 188–194s, 271–276s) xem từng 0.2s: khoảng cách đúng 5 pha, sai 4 (tắc bóng một người ngã mà vẫn giữ bóng; chuyền về thủ môn bị đọc thành chuyền trượt; tắc bóng rồi chuyền bị đọc thành một pha chuyền trượt), bỏ sót 6; chạm bóng đúng 11, không sai pha nào, 1 pha chưa phân xử được. Cả sáu chương, kiểm tra năm pha chuyền trượt của một cầu thủ: lúc đầu sai cả năm (hai pha là chân họ chạm bóng khi đang áp sát người có bóng, một pha phá bóng, một pha dẫn bóng dọc mép dưới khung hình không có box, một pha chưa rõ); sau khi thêm quy tắc áp sát, phá bóng và chạm lẻ còn hai pha (pha dẫn bóng ở mép dưới và pha chưa rõ). Cụm người ở xa camera vẫn khó phân xử với cả hai cách. Các số dưới đây được kiểm tra với cách đo khoảng cách.

Chương 6 ngày 20261117 (8:52), kiểm tra theo mẫu trên video: tìm đủ ba bàn từ giao bóng (hai bàn có tên người ghi, một bàn bóng khuất); đúng 9/12 pha chuyền chuẩn và 9–10/11 pha chuyền trượt; tắc bóng từng bị đếm trùng trước khi gộp pha tranh chấp (đúng 5/10), nay còn 3–4 pha mỗi video. Cả sáu chương, kiểm tra từng bàn trên video: 6 bàn (Đỏ 3–3 Vàng), đúng thời điểm và đúng đội sau hai lần sửa (pha dẫn bóng qua chấm giữa sân bị đọc thành giao bóng; bóng được mang về giữa sân che mất lúc bóng vào lưới); 3 bàn không rõ người ghi (bóng khuất, hoặc đội thủng lưới chạm bóng cuối như khi tranh chấp trước khung thành). Cú sút ngoài bàn thắng (13 cú ở chương 1–4) phần lớn hợp lý; sút xa bóng lăn về tay thủ môn được tính là bị cản phá. Chương 5 (kiểm tra 12 pha mỗi loại): đúng 10 pha chuyền chuẩn, 8–9 pha chuyền trượt và 7 pha tắc bóng; sai chủ yếu ở tắc bóng giữa đám đông (không rõ ai lấy được bóng) và tắc bóng bị đọc thành chuyền bị cắt. Số liệu từng người dùng để so ai chuyền / giành bóng nhiều, không dùng để soi từng pha. Cú sút ngoài bàn thắng chỉ tìm được qua pha thủ môn bắt và bóng ra biên ngang: cú sút bị hậu vệ chặn tính là mất bóng, cú sút về khung phải bay ra khỏi hình phần lớn bị sót. Cầu thủ sát camera bị mép dưới cắt box nên lần giữ bóng ở đó hay bị mất.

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
- Chưa tách đội hình khi tấn công / phòng ngự (đã biết ai giữ bóng, xem ở trên).
- Thủ môn chỉ được gán đội cho phần sự kiện (theo người họ chuyền cho); quãng đường và đội hình vẫn tách riêng.
- Video 90 phút có đổi sân giữa hiệp: heatmap và vị trí trung bình nên tách theo hiệp.
