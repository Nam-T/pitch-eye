# Nối track (stitching): cùng một người sau khi mất hình

`pitch-eye clean` biến track thô của tracker thành từng cầu thủ (`player_track`):

```
track thô → phân đội → cắt chỗ tráo ID → phân đội lại → gộp box trùng → đọc ngoại hình từ video → nối theo bậc
```

```bash
uv run pitch-eye clean outputs/tracks.csv --video <video>   # có so ngoại hình (nên dùng)
uv run pitch-eye clean outputs/tracks.csv                    # không có video: chỉ nối mất hình <= 3s
```

## 1. Phân đội (`teams.py`)
k-means 2 cụm trên màu thân áo (Lab a, b). Track chỉ thuộc một đội khi màu **đủ gần** màu bib đội đó (<= 0.6 x khoảng cách giữa hai màu bib). Áo màu khác (thủ môn áo xanh dương) → `team = -1`, không bị ép vào đội gần nhất. Thủ môn cũng là người cần nối, nên gán sai đội làm thủ môn bị đổi ID (hai đoạn khác đội thì không bao giờ nối).

## 2. Cắt chỗ tráo ID (`split.py`)
Tracker đôi khi nhảy từ người này sang người khác (chen nhau ở khung thành, chạy cắt qua nhau). Mỗi frame của track **bỏ phiếu màu bib** nó thấy (frame chạm box khác, hoặc thân áo ít màu, không bỏ phiếu). Đọc chuỗi phiếu trên **toàn bộ track**; một màu phải giữ liên tục >= 2s (>= 15 phiếu) mới tính là một người; chỗ chuyển hẳn sang màu bib đội kia thì cắt.

Đo trên trận thật:
- Tracker có lần nhảy sang người khác rồi nhảy về mà hai box **không hề chạm nhau**, nên phải đọc cả track chứ không chỉ lúc chạm.
- Lật màu < 2s đều là báo nhầm: đối thủ không được detect chạy qua trước mặt, ánh sáng, box trôi ra cỏ ở cuối track. Tráo thật giữ màu đội kia nhiều giây.
- Phiếu "không bib" bị bỏ: bib trong bóng tối và áo xanh của thủ môn đều lúc trên lúc dưới ngưỡng màu.
- **Không dùng ngoại hình (áo trong) để cắt**: thay đổi lớn nhất trước/sau một lúc rủi ro hóa ra là CÙNG một người chạy từ vùng sáng sang vùng tối. Ánh sáng làm ngoại hình đổi nhiều hơn khác biệt giữa hai đồng đội.

Giới hạn: tráo giữa hai người **cùng đội** chưa cắt được; tráo ngắn < 2s giữ nguyên.

## 3. Gộp box trùng (`duplicates.py`)
Khi có người đi ngang trước mặt cầu thủ, detector lúc vẽ một box to bao cả hai, lúc vẽ box riêng cho cầu thủ, và tracker cấp ID mới cho box thứ hai. Hai ID **thay phiên nhau trên CÙNG một người** (video mẫu: cầu thủ 5 lúc là 5, lúc là 72). Track ngắn (<= 10s), cùng đội, luôn ở gần (trung vị <= 2.5m) một track dài hơn và **hiếm khi có mặt cùng frame** với nó (<= 30% frame) → gộp vào track đó; frame có cả hai thì bỏ box trùng.

Hai đồng đội chạy cạnh nhau thì khác: cả hai được detect trong cùng frame (> 90%), nên không bị gộp. Video mẫu: 4 box trùng (44/72 đo được 11% frame chung, các cặp đồng đội gần nhau 74–100%).

## 4. Ngoại hình (`appearance.py`)
Histogram màu Lab của **tay áo trong (phần ngoài bib), quần, tất/ống chân, giày**, bỏ pixel cỏ, cân bằng sáng CLAHE. Lấy mẫu mọi box rõ (không chạm box khác, conf >= 0.5, cao >= 60px) mỗi 5 frame trong **một lượt đọc video**; mỗi track gộp từ 70% crop nét nhất. < 6 crop → không biết ngoại hình.

Đo (cùng người: đầu vs cuối một track dài; khác người: đồng đội cùng bib có mặt cùng lúc):

| Khoảng cách ngoại hình | <= 0.22 | <= 0.30 | <= 0.45 |
|---|---|---|---|
| Giữ được cặp cùng người | 23% | 70% | ~100% |
| Lọt cặp khác người | 0.4% | 6% | 54% |

Đã thử và loại: chuẩn hóa sáng theo màu cỏ (sân cắt sọc), đặc trưng YOLO (AUC ~0.65), model re-ID OSNet/OSNet-AIN có sẵn (AUC ~0.80, kém so màu với góc quay từ trên cao).

## 5. Luật nối (`stitch.py`, mất hình càng lâu càng khắt khe)

| Bậc | Mất hình | Điều kiện | Tình huống |
|---|---|---|---|
| short | <= 3s | cùng đội, chạy kịp (8 m/s + 3m), ngoại hình <= 0.45 nếu biết | bị che, chen nhau; ngoại hình **chặn thay người nhanh** |
| medium | <= 10s | như trên + ngoại hình **bắt buộc** <= 0.30 | mất dấu giữa sân |
| long | không giới hạn | ngoại hình <= 0.22 **và** hơn mọi ứng viên khác >= 0.03 | **ra uống nước rồi vào lại** |

**Không ai biến mất giữa sân.** Thay người và ra uống nước đều diễn ra ở vạch sân. Nếu điểm mất VÀ điểm hiện lại đều cách mọi vạch >= 2m, mất hình <= 10s và chạy kịp tới, thì ngoại hình **không được chặn**, chỉ dùng để xếp hạng ứng viên (link ghi `interior: true`). Video mẫu: cầu thủ quay lưng về camera khi dốc bóng, mất detect 1.5s, ngoại hình đo được 0.48 (vượt ngưỡng chặn 0.45) dù đúng người.

- Mỗi bậc ghép một-một toàn cục (Hungarian), trên các chuỗi đã nối ở bậc trước; ngoại hình chuỗi gộp từ mọi đoạn.
- Hai track có mặt cùng lúc không bao giờ bị nối (là hai người).
- Sai số vị trí 3m: ở sát khung thành lưới che chân, điểm chân lệch (thủ môn "đứng sau vạch" -1.2m).
- Track rác: < 1s hoặc conf trung bình < 0.5.
- **Người ngoài biên** (cổ vũ, dự bị khởi động): < 50% thời gian trong vạch sân (dung sai 0.5m) → bỏ, ghi vào `sideline_tracks`.

Nguyên tắc: **nối nhầm tệ hơn bỏ sót**. Nối nhầm gộp số liệu hai người; bỏ sót thì sửa ở bước gán tên thủ công. Ngưỡng medium/long được siết sau khi xem ảnh: mọi link dài đúng người có khoảng cách <= 0.21, một link sai ở 0.254; một link medium sai ở 0.353.

## Đọc kết quả
`clean` in các lần cắt, số ID mỗi đội, **số người tối đa cùng lúc** (6 người mặc bib/đội; hai thủ môn ở nhóm không bib; vượt quá kéo dài = gán nhầm đội hoặc box trùng) và số link theo bậc. `.meta.json` lưu `splits`, `duplicates`, `links` (`gap_s`, `distance_m`, `appearance`, `tier`, `interior`), `junk_tracks`, `sideline_tracks`. CSV có cột `source_track` (track gốc trước khi cắt).

Video mẫu (2 phút): 14 chuỗi chính phủ > 80s = đúng 6 cầu thủ bib + 1 thủ môn mỗi đội, **hai thủ môn mỗi người một ID** (phủ 113s và 125s / 128s); 13/14 chuỗi phủ >= 100s. Còn 9 mảnh ngắn (< 30s) cho bước gán tên.

## Kiểm tra bằng mắt
Số liệu không thay được việc xem ảnh: khi đổi ngưỡng, cắt crop hai bên mỗi link / mỗi lần cắt và xem. Mọi ngưỡng ở đây đã được chỉnh theo cách đó.
