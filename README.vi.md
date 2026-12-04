# pitch-eye

[English](README.md) | Tiếng Việt

Phân tích video cầu thủ từ camera cố định (GoPro HERO7 Black) quay toàn cảnh sân bóng từ trên cao.

## Demo
![pitch-eye demo: box theo đội, ID cố định, bản đồ sân góc trên trái](docs/media/demo.gif)

Trận 7 người ngày 11/10/2026, đoạn 10 giây. Box màu theo đội, thủ môn màu trắng, mỗi cầu thủ giữ một ID cả trận; góc trên trái là vị trí trên sân (mét), chấm rỗng là vị trí suy ra lúc camera không thấy. Video đầy đủ (2 phút 8 giây, 720p): [docs/media/demo.mp4](docs/media/demo.mp4). Video được đăng với sự đồng ý của người quay; tên cầu thủ không có trong repo.

## Mục tiêu
- Sửa méo fisheye và homography: đổi tọa độ ảnh sang tọa độ sân (mét)
- Detect và track cầu thủ, bóng (YOLO + ByteTrack)
- Phân đội theo màu áo
- Analytics: heatmap, quãng đường, tốc độ, đội hình

## Pipeline
```mermaid
flowchart LR
  A[Video GoPro 7] --> B[Sửa méo fisheye]
  B --> C[Homography về sân 2D]
  C --> D[Detect cầu thủ/bóng]
  D --> E[Tracking + ID]
  E --> F[Heatmap, tốc độ, đội hình]
  E --> G[Chuyền, sút, bàn thắng, tắc bóng]
```

## Bắt đầu
```bash
uv sync
uv run pitch-eye info path/to/video.MP4
uv run pitch-eye calibrate path/to/video.MP4 --at 10 --date 20261011  # mở phiên outputs/<ngày>/<tên video>/, xem docs/vi/calibration.md
uv run pitch-eye detect path/to/video.MP4                    # YOLO -> outputs/<ngày>/<tên video>/detections.npz
uv run pitch-eye track                                       # track theo đội -> tracks.csv
uv run pitch-eye clean                                       # nối thành từng cầu thủ, xem docs/vi/stitching.md
uv run pitch-eye detect-ball                                 # ứng viên bóng -> balls.npz
uv run pitch-eye events                                      # đường bóng; chuyền, sút, bàn thắng, tắc bóng, xem docs/vi/analytics.md
uv run pitch-eye render                                      # vẽ kết quả lên video
uv run pitch-eye analyze                                     # quãng đường, tốc độ, heatmap, PDF xếp hạng
uv run pitch-eye day 20261117                                # tổng hợp cả ngày qua các video (cũng tự chạy sau analyze)
uv run pitch-eye sessions                                    # các video đã xử lý và bước đã chạy
```

Mỗi video có một thư mục riêng `outputs/<ngày>/<tên video>/` (phiên, tên `YYYYMMDD/<tên video>`), một ngày có thể có nhiều video. Ngày trận lấy từ `--date YYYYMMDD` khi mở phiên mới (lệnh đầu tiên với video đó); nếu đồng hồ GoPro đã được chỉnh đúng thì ngày đọc tự động từ file MP4 (video mẫu ghi 2016-01-01 do chưa chỉnh giờ, nên phải truyền `--date`). Lần sau, lệnh có video tự tìm lại phiên theo tên file. Các lệnh còn lại dùng phiên gần nhất, hoặc phiên chỉ định bằng `-s 20261011/GX043492` (hoặc `-s GX043492` nếu chỉ một ngày có video tên đó). Đường dẫn video được lưu lại trong phiên, nên `clean` và `render` không cần nhập lại. Tên cầu thủ để ở `outputs/<ngày>/<tên video>/names.json` (xem docs/vi/analytics.md).

Nếu camera đặt **đúng chỗ cũ**, có thể dùng lại calibration của video trước: `pitch-eye detect <video mới> --calibration outputs/<ngày>/<video cũ>/calibration.json`. Nếu camera đã dời chỗ thì phải chạy `calibrate` lại.

Cần file weights YOLO đặt ở `weights/yolo26m.pt` (tải từ Ultralytics).

## Tài liệu
- [Calibration: click mốc sân](docs/vi/calibration.md)
- [Tracking + nối track](docs/vi/stitching.md)
- [Phân tích: quãng đường, tốc độ, heatmap, PDF](docs/vi/analytics.md)

## Cấu trúc (`src/pitch_eye/`)
```
ingest/        # đọc video, cắt frame, hiệu chỉnh ống kính
calibration/   # homography sân
detection/     # detect cầu thủ, bóng
tracking/      # gán ID
analytics/     # chỉ số, heatmap
viz/           # vẽ kết quả, dashboard
```

## Tham khảo
- [roboflow/sports](https://github.com/roboflow/sports)
- [SoccerTrack](https://github.com/AtomScott/SoccerTrack)
- [floodlight](https://github.com/floodlight-sports/floodlight)
- [mplsoccer](https://github.com/andrewRowlinson/mplsoccer)
