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
uv run pitch-eye calibrate <video> --at 10   # click mốc sân, 1 lần / lần đặt camera
uv run pitch-eye refit outputs/calibration.json --video <video>  # fit lại từ click đã lưu, không mở GUI
# kích thước sân: --length/--width/--goal-width; không truyền thì lấy từ file đã lưu, rồi đến DEFAULT_PITCH
```

## Cấu trúc (`src/pitch_eye/`)
- `cli.py`: entry point `pitch-eye`
- `ingest/`: đọc video, cắt frame, hiệu chỉnh ống kính
- `calibration/`: template sân (`pitch.py`), camera model homography + méo ống kính (`model.py`), fit từ click (`fit.py`), overlay/top-down/mask (`render.py`), GUI click (`ui.py`), file JSON (`io.py`)
- `detection/`: detect cầu thủ, bóng, trọng tài
- `tracking/`: gán ID theo thời gian
- `analytics/`: tính chỉ số, heatmap
- `viz/`: vẽ kết quả lên video, dashboard

## Stack
Python 3.12 (uv), OpenCV, Ultralytics YOLO, supervision (ByteTrack), PyTorch MPS (Apple Silicon). Dev: ruff, mypy strict, pytest. Tham khảo: roboflow/sports, SoccerTrack, floodlight, mplsoccer.

## Lưu ý domain
- Sân 7 người, 50x30m, khung thành rộng 3.6m (`DEFAULT_PITCH` trong `calibration/pitch.py`, ghi đè bằng flag CLI). Camera đặt trên cao ở giữa đường biên dọc (ngang vạch giữa sân), quay nghiêng xuống thấy toàn sân: cầu thủ phía xa trông nhỏ hơn, cần chú ý khi detect.
- GoPro 7 ở chế độ Wide/SuperView méo fisheye nặng: ưu tiên quay chế độ Linear, hoặc phải undistort trước khi tính homography.
- Camera cố định, nên homography chỉ cần tính một lần cho mỗi buổi quay (trừ khi camera bị xê dịch).
- Hệ tọa độ sân (mét): x dọc sân, 0 ở đường biên ngang bên TRÁI ảnh; y ngang sân, 0 ở biên dọc GẦN camera.
- Video hiện tại quay SuperView (méo không đều, kéo giãn ngang): camera model có thêm hệ số `kx` cho chiều ngang.
- Biên dọc gần camera: đoạn giữa bị khung thành dưới chân camera che, hai đầu lộ ra ở góc dưới trái/phải ảnh (do méo thùng). Cần click `sideline_near` ở đó và 4 chân cột khung thành, không thì nửa sân gần camera bị ngoại suy. Sân không kẻ chấm giữa sân: không click `center_spot`.
- Đánh giá calibration theo mét (`FitReport.rms_m`), không theo pixel: 1px ở biên xa ~0.15m, ở biên gần ~0.02m.
- Có các sân bên cạnh trong khung hình: dùng `pitch_mask` để bỏ người ngoài sân.

## Tài liệu
- `docs/calibration.md`: giải thích các mốc sân (near/far, vạch và điểm), cách click, xử lý khi kết quả sai. Đổi tên mốc hoặc luồng calibrate thì cập nhật file này.

## Quy tắc
Chi tiết trong `.claude/rules/`:
- `git.md`: quy tắc commit message
- `data-privacy.md`: video, dữ liệu, secret (repo public)
