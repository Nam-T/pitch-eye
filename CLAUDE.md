# pitch-eye

Phân tích video cầu thủ từ camera cố định (GoPro HERO7 Black) đặt trên cao, quay toàn cảnh sân bóng.
Repo: https://github.com/Nam-T/pitch-eye (public)

## Pipeline
video → sửa méo fisheye → homography (pixel → tọa độ sân, mét) → detect cầu thủ/bóng → tracking (gán ID) → phân đội → analytics (heatmap, quãng đường, tốc độ, đội hình) → viz

## Cấu trúc
- `ingest/`: đọc video, cắt frame, hiệu chỉnh ống kính
- `calibration/`: homography sân
- `detection/`: detect cầu thủ, bóng, trọng tài
- `tracking/`: gán ID theo thời gian
- `analytics/`: tính chỉ số, heatmap
- `viz/`: vẽ kết quả lên video, dashboard

## Stack (dự kiến)
Python, OpenCV, Ultralytics YOLO, supervision (ByteTrack). Tham khảo: roboflow/sports, SoccerTrack, floodlight, mplsoccer.

## Lưu ý domain
- GoPro 7 ở chế độ Wide/SuperView méo fisheye nặng: ưu tiên quay chế độ Linear, hoặc phải undistort trước khi tính homography.
- Camera cố định, nên homography chỉ cần tính một lần cho mỗi buổi quay (trừ khi camera bị xê dịch).

## Quy tắc
Chi tiết trong `.claude/rules/`:
- `git.md`: quy tắc commit message
- `data-privacy.md`: video, dữ liệu, secret (repo public)
