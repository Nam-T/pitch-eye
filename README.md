# pitch-eye

Phân tích video cầu thủ từ camera cố định (GoPro HERO7 Black) quay toàn cảnh sân bóng từ trên cao.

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
```

## Bắt đầu
```bash
uv sync
uv run pitch-eye info path/to/video.MP4
uv run pitch-eye calibrate path/to/video.MP4 --at 10        # mở phiên outputs/<tên video>/, xem docs/calibration.md
uv run pitch-eye detect path/to/video.MP4                    # YOLO -> outputs/<tên video>/detections.npz
uv run pitch-eye track                                       # track theo đội -> tracks.csv
uv run pitch-eye clean                                       # nối thành từng cầu thủ, xem docs/stitching.md
uv run pitch-eye render                                      # vẽ kết quả lên video
uv run pitch-eye analyze                                     # quãng đường, tốc độ, heatmap, PDF xếp hạng
uv run pitch-eye sessions                                    # các video đã xử lý và bước đã chạy
```

Mỗi video có một thư mục riêng `outputs/<tên video>/` (phiên). Lệnh có tham số video tự chọn phiên theo tên file. Các lệnh còn lại dùng phiên gần nhất, hoặc phiên chỉ định bằng `-s <tên>`. Đường dẫn video được lưu lại trong phiên, nên `clean` và `render` không cần nhập lại. Tên cầu thủ để ở `outputs/<tên video>/names.json` (xem docs/analytics.md).

Nếu camera đặt **đúng chỗ cũ**, có thể dùng lại calibration của video trước: `pitch-eye detect <video mới> --calibration outputs/<video cũ>/calibration.json`. Nếu camera đã dời chỗ thì phải chạy `calibrate` lại.

Cần file weights YOLO đặt ở `weights/yolo26m.pt` (tải từ Ultralytics).

## Tài liệu
- [Calibration: click mốc sân](docs/calibration.md)
- [Tracking + nối track](docs/stitching.md)
- [Phân tích: quãng đường, tốc độ, heatmap, PDF](docs/analytics.md)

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
