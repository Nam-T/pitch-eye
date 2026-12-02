# pitch-eye

Phân tích video cầu thủ từ camera cố định (GoPro HERO7 Black) đặt trên cao, quay toàn cảnh sân bóng.
Repo: https://github.com/Nam-T/pitch-eye (public)

## Pipeline
video → sửa méo fisheye → homography (pixel → tọa độ sân, mét) → detect cầu thủ/bóng → tracking (gán ID) → phân đội → analytics (heatmap, quãng đường, tốc độ, đội hình) → viz

## Lệnh
```bash
uv sync                                   # cài dependencies (Python 3.12, arm64)
uv run pytest                             # test
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests                     # strict type check
uv run pitch-eye info <video>             # xem metadata video
uv run pitch-eye extract-frames <video> -o outputs/frames --every 1
```

## Cấu trúc (`src/pitch_eye/`)
- `cli.py`: entry point `pitch-eye`
- `ingest/`: đọc video, cắt frame, hiệu chỉnh ống kính
- `calibration/`: homography sân
- `detection/`: detect cầu thủ, bóng, trọng tài
- `tracking/`: gán ID theo thời gian
- `analytics/`: tính chỉ số, heatmap
- `viz/`: vẽ kết quả lên video, dashboard

## Stack
Python 3.12 (uv), OpenCV, Ultralytics YOLO, supervision (ByteTrack), PyTorch MPS (Apple Silicon). Dev: ruff, mypy strict, pytest. Tham khảo: roboflow/sports, SoccerTrack, floodlight, mplsoccer.

## Lưu ý domain
- Sân 7 người. Camera đặt trên cao ở giữa đường biên dọc (ngang vạch giữa sân), quay nghiêng xuống thấy toàn sân: cầu thủ phía xa trông nhỏ hơn, cần chú ý khi detect.
- GoPro 7 ở chế độ Wide/SuperView méo fisheye nặng: ưu tiên quay chế độ Linear, hoặc phải undistort trước khi tính homography.
- Camera cố định, nên homography chỉ cần tính một lần cho mỗi buổi quay (trừ khi camera bị xê dịch).

## Quy tắc
Chi tiết trong `.claude/rules/`:
- `git.md`: quy tắc commit message
- `data-privacy.md`: video, dữ liệu, secret (repo public)
