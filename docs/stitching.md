# Nối track (stitching): cùng một người sau khi mất hình

`pitch-eye clean` gom các đoạn track rời rạc thành từng cầu thủ (`player_track`).

```bash
uv run pitch-eye clean outputs/tracks.csv --video <video>   # có so ngoại hình (nên dùng)
uv run pitch-eye clean outputs/tracks.csv                    # không có video: chỉ nối mất hình <= 3s
```

## Vì sao ID bị tách
Tracker mất dấu khi cầu thủ bị che, chen nhau ở khung thành, chạy nhòe, hoặc ra khỏi sân (uống nước, thay người). Bib cả đội giống nhau và không có số, nên **màu bib không phân biệt được người**.

## Dấu hiệu nhận lại người: ngoại hình ngoài bib
`tracking/appearance.py` mô tả mỗi track bằng histogram màu Lab của **tay áo trong (phần ngoài bib), quần, tất/ống chân, giày**, bỏ pixel cỏ, cân bằng sáng bằng CLAHE, chỉ lấy crop **rõ nét** và **không chạm người khác**. Track có dưới 6 crop rõ thì ngoại hình = không biết.

Đo trên trận thật (cùng người: đầu vs cuối một track dài; khác người: đồng đội cùng bib có mặt cùng lúc):

| Khoảng cách ngoại hình | <= 0.28 | <= 0.36 | <= 0.45 |
|---|---|---|---|
| Giữ được cặp cùng người | 57% | 84% | ~100% |
| Lọt cặp khác người | 3% | 19% | 54% |

Đã thử và loại: chuẩn hóa sáng theo màu cỏ (sân cắt sọc nên cỏ không đều màu), đặc trưng của YOLO (AUC ~0.65), model re-ID OSNet/OSNet-AIN có sẵn (AUC ~0.80, kém hơn so màu với góc quay từ trên cao).

## Luật nối (theo bậc, mất hình càng lâu càng khắt khe)

| Bậc | Mất hình | Điều kiện | Tình huống |
|---|---|---|---|
| short | <= 3s | cùng đội, chạy kịp (8 m/s + 2m), ngoại hình <= 0.45 nếu biết | bị che, chen nhau; ngoại hình **chặn thay người nhanh** |
| medium | <= 10s | như trên + ngoại hình **bắt buộc** <= 0.36 | mất dấu giữa sân |
| long | không giới hạn | ngoại hình <= 0.28 **và** hơn mọi ứng viên khác >= 0.03 | **ra uống nước rồi vào lại** |

- Mỗi bậc ghép một-một toàn cục (Hungarian), trên các chuỗi đã nối ở bậc trước; ngoại hình của chuỗi gộp từ mọi đoạn.
- Hai track cùng có mặt một lúc không bao giờ bị nối (là hai người).
- Track rác: < 1s hoặc độ tin cậy trung bình < 0.5.
- **Người ngoài biên** (cổ vũ, dự bị khởi động): < 50% thời gian đứng trong vạch sân (dung sai 0.5m) → bỏ, ghi vào `sideline_tracks` trong `.meta.json`.

Nguyên tắc: **nối nhầm tệ hơn bỏ sót**. Nối nhầm gộp số liệu hai người; bỏ sót thì sửa được ở bước gán tên thủ công.

## Đọc kết quả
`clean` in số ID mỗi đội, **số người tối đa cùng lúc** (7 người/đội, thủ môn cũng mặc bib; nhiều hơn kéo dài = có người bị gán nhầm đội hoặc box trùng) và số lần nối theo bậc. `.meta.json` lưu từng link (`gap_s`, `distance_m`, `appearance`, `tier`).

Kết quả video mẫu (2 phút): 47 ID (chỉ nối <= 3s) → 28 ID. 16 link medium/long đều được kiểm tra bằng mắt là đúng người; một link cũ của cách nối theo vị trí (1→17) hóa ra **sai người** và đã được sửa.

## Giới hạn hiện tại
- Track bị **tráo ID ngay bên trong** (hai người chen nhau ở khung thành, tracker nhảy box sang người khác) chưa được tự cắt.
- Cặp ở vùng xám (0.28–0.36 với mất hình dài) cố ý không nối: để bước gán tên thủ công.
