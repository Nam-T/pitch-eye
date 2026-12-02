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
uv run pitch-eye extract-frames path/to/video.MP4 -o outputs/frames --every 1
uv run pitch-eye calibrate path/to/video.MP4 --at 10        # xem docs/calibration.md
uv run pitch-eye detect path/to/video.MP4                    # YOLO, lưu outputs/detections.npz
uv run pitch-eye track                                       # track theo đội -> outputs/tracks.csv
uv run pitch-eye clean --video path/to/video.MP4             # nối thành từng cầu thủ, xem docs/stitching.md
uv run pitch-eye render path/to/video.MP4                    # vẽ kết quả lên video
```

Cần file weights YOLO đặt ở `weights/yolo26m.pt` (tải từ Ultralytics).

## Tài liệu
- [Calibration: click mốc sân](docs/calibration.md)
- [Tracking + nối track](docs/stitching.md)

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
