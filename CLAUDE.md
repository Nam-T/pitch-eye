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
# Mỗi video một phiên outputs/<YYYYMMDD>/<tên video>/ (src/pitch_eye/session.py); ngày: --date > phiên cũ cùng tên video > ngày GoPro ghi
# trong MP4 (chỉ khi đồng hồ đã chỉnh, video mẫu ghi 2016) > báo lỗi. Lệnh khác dùng phiên gần nhất (outputs/.current) hoặc -s NGÀY/VIDEO. Đường dẫn mặc định đều nằm trong phiên.
uv run pitch-eye sessions                 # liệt kê phiên + bước đã chạy
uv run pitch-eye extract-frames <video> --every 1
uv run pitch-eye calibrate <video> --at 10 --date 20261011   # click mốc sân, 1 lần / lần đặt camera
uv run pitch-eye refit --video <video>  # fit lại từ click đã lưu, không mở GUI
# kích thước sân: --length/--width/--goal-width; không truyền thì lấy từ file đã lưu, rồi đến DEFAULT_PITCH
uv run pitch-eye detect <video>   # YOLO 1 lần (~7.5 phút / 2 phút video) -> detections.npz (box + màu thân áo); camera đúng chỗ cũ: --calibration outputs/<ngày>/<video cũ>/calibration.json
uv run pitch-eye track            # đọc detections.npz, track theo đội (vài giây) -> tracks.csv (mét)
uv run pitch-eye clean [--no-subs-before 123] [--sub 0@1:18.5 ...]  # chưa thay người trước 2:03: mọi mảnh lẻ phải là người đang đá; --sub: các lần thay người (đội@thời gian trong video[=ID người vào nếu đã đá trước đó], ±15s), danh sách biết suốt video; chương GoPro trước cùng ngày (hoặc --after NGÀY/VIDEO) thì mang cầu thủ + ID + tên sang, và dùng cầu thủ video trước làm gallery gắn nhãn từng mảnh (đúng người / người mới) để đường đi không trôi sang đồng đội trông giống, rồi sửa cả đường đi (hoán đổi đoạn, kể cả ai ra sân ở lần thay nào) theo nhãn; cắt cả cú nhảy giữa thủ môn (không bib) và cầu thủ (bib); phân đội, cắt chỗ tráo ID, bỏ rác + người ngoài biên, nối đoạn theo vị trí + ngoại hình -> tracks_clean.csv (+ .meta.json); video lấy từ phiên
uv run pitch-eye detect-ball       # YOLO class bóng, conf 0.05 (~35 phút / video 9 phút) -> balls.npz; chạy riêng, không cần detect lại người
uv run pitch-eye pose              # YOLO-pose (weights/yolo26m-pose.pt) trên ảnh cắt cầu thủ trong 5m quanh bóng (~7 phút / video 9 phút) -> poses.npz; cần detect-ball + clean
uv run pitch-eye events            # có poses.npz thì giữ bóng = chạm ở cổ chân (bóng chậm lại/đổi hướng), không thì theo khoảng cách 1.2m; đường bóng -> ball.csv; chuyền/sút/bàn thắng/kiến tạo/tắc bóng -> events.csv; sửa sau khi xem video: events_review.json (drop/set/add theo khóa "thời gian loại cầu thủ")
uv run pitch-eye render <video>   # vẽ tracks_clean.csv (+ ball.csv nếu có) lên video (màu theo đội), không chạy lại YOLO
uv run pitch-eye analyze          # quãng đường, tốc độ, heatmap, đội hình -> analysis/ (report.html + ranking.pdf, chỉ lưu trên máy); tên cầu thủ từ names.json trong phiên (KHÔNG commit)
uv run pitch-eye day [20261117]   # tổng hợp ngày: ghép mọi video đã clean của ngày (cùng tên / ID mang sang = một người, đội theo màu bib) -> outputs/<ngày>/analysis/; tự chạy sau analyze khi ngày có >= 2 video
```

## Cấu trúc (`src/pitch_eye/`)
- `cli.py`: entry point `pitch-eye`
- `ingest/`: đọc video, cắt frame, hiệu chỉnh ống kính, `mp4.py` đọc ngày quay (mvhd)
- `calibration/`: template sân (`pitch.py`), camera model homography + méo ống kính (`model.py`), fit từ click (`fit.py`), overlay/top-down/mask (`render.py`), GUI click (`ui.py`), file JSON (`io.py`)
- `detection/`: `Detections` (box, conf, class, track_id, foot point), `PlayerDetector` (YOLO, MPS), `points_in_mask`
- `detection/cache.py`: `DetectionCache` lưu mọi detection trong sân + màu thân áo (npz) để chạy lại tracking không cần YOLO
- `tracking/`: `PlayerTracker` (ByteTrack của Ultralytics dùng độc lập, team-aware: track đã rõ màu bib không bao giờ khớp sang box màu khác), `pipeline.py` (`detect_video` → `team_model_from_detections` → `track_detections`), ghi CSV
  - `colors.py` màu thân áo (Lab a/b + tỉ lệ pixel có màu), `table.py` đọc/ghi CSV + tóm tắt từng track, `teams.py` phân 2 đội bằng k-means (không gán cứng màu), `appearance.py` ngoại hình ngoài bib (tay áo trong, quần, tất, giày) để nhận lại người, `split.py` cắt track khi tracker nhảy sang người đội kia (phiếu màu bib từng frame), cắt chỗ track sống lại sau mất hình >= 0.5s, đội theo phiếu frame đứng riêng (`vote_teams`), `duplicates.py` gộp box trùng (hai ID thay phiên trên một người) + trả ID gốc khi ID mới chiếm cầu thủ trước lúc ID cũ tắt (`find_handovers`), `stitch.py` bỏ rác/người ngoài biên + nối đoạn theo bậc khoảng mất hình (tốt nhất trước, rồi nhìn lại từng mối nối bằng ngoại hình cả chuỗi trước/sau và gỡ mối sai), `clean.py` ghép toàn bộ luồng `clean` (`clean_tracks`), `smooth.py` làm mượt đường đi (Kalman + RTS, nhiễu theo khoảng cách camera, bỏ điểm nhảy vô lý; giữ `x_m_raw`, thêm `speed_mps`), `fill.py` điền vị trí lúc cầu thủ trên sân không detect được (cột `filled`: 0 đo, 1 nội suy, 2 giữ vị trí), `identity.py` kho ảnh cầu thủ: học LDA từ các chuỗi dài của chính trận, rà ngược từng đoạn và nhận lại mảnh lẻ, `swaps.py` cắt track nhảy sang đồng đội (cú nhảy vị trí / áp sát + ngoại hình LDA đổi và giống đồng đội), `carry.py` lấy cầu thủ ở frame cuối video trước (ID, màu bib, vị trí, crop) cho video sau của cùng trận, `roster.py` danh sách đóng (`--no-subs-before`, `--sub`, người mang sang mở đầu đường đi): chia mọi mảnh thành đúng 6 + 6 + 2 người (+ 1 đường ra / 1 đường vào mỗi lần thay) bằng Hungarian (phủ đường đi chi phí nhỏ nhất), mảnh không hợp ai thì bỏ
- `viz/`: `Marks` + `compose_frame` (box, nhãn, minimap góc trên trái), `render.py` vẽ lại video từ bảng track
- `detection/pose.py`: `Poses` khung xương (17 điểm COCO, pixel ảnh) của cầu thủ gần bóng, `poses_near_ball` (crop có lề, khung xương trùng box track nhất), `YoloPose`
- `detection/ball.py`: `BallCandidates` mọi box bóng trong sân (+3m) để chọn đường bóng sau; `tracking/ball.py` bỏ vật đứng yên / box sai cỡ / box trên áo cầu thủ (trừ bóng sát cổ chân theo khung xương: `at_a_foot`) rồi chọn đường bóng (DP theo ứng viên), nội suy khoảng trống <= 0.5s
- `analytics/`: `events.py` giữ bóng -> chuyền/sút/tắc bóng, bàn thắng suy ra từ giao bóng giữa sân (khung thành phải nằm NGOÀI khung hình: bàn ở đó không thấy bóng vào; bóng khuất trước bàn thì người ghi = -1 "không rõ"), `day.py` ghép các video của một ngày thành một bảng, `stats.py` quãng đường / tốc độ / vùng tốc độ / nước rút (tốc độ max = tốt nhất trong 1s), `heatmap.py`, `shape.py` vị trí trung bình + dài/rộng đội hình, `report.py` ghi CSV/JSON/PNG/report.html. Chi tiết: `docs/en/analytics.md`
- `viz/plots.py`: ảnh sân nhìn từ trên (heatmap, vị trí trung bình)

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
Tiếng Anh là bản chính (`README.md`, `docs/en/`), bản tiếng Việt cùng tên file (`README.vi.md`, `docs/vi/`). Sửa nội dung thì cập nhật CẢ HAI bản; link trong bản tiếng Việt trỏ sang bản tiếng Việt. Ảnh/video demo dùng chung ở `docs/media/`.
- `docs/en/calibration.md`: giải thích các mốc sân (near/far, vạch và điểm), cách click, xử lý khi kết quả sai. Đổi tên mốc hoặc luồng calibrate thì cập nhật file này.
- `docs/en/analytics.md`: các số đo, cách tính và giới hạn. Đổi cách tính trong `analytics/` thì cập nhật file này.
- `docs/en/stitching.md`: luật nối track, ngưỡng ngoại hình và số đo đằng sau. Đổi ngưỡng/luật trong `stitch.py` thì cập nhật file này.

## Detect / tracking
- Weights đặt ở `weights/` (gitignore), mặc định `weights/yolo26m.pt` (Ultralytics chính thức). Code không tự tải weights.
- Ultralytics bị tắt auto-install/download (`YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`): thêm dependency qua `pyproject.toml` + `uv`.
- `imgsz` 1920 là điểm cân bằng: 3840 chỉ thêm ~1 người mà chậm 4.5x. Tốc độ ~8.5 fps trên M4 Pro (MPS).
- Lọc người ngoài sân bằng foot point trong `pitch_mask` (margin 1.5m) TRƯỚC khi track.
- ID bị tách khi cầu thủ bị che, chen nhau ở khung thành hoặc ra khỏi sân. Đội có THAY NGƯỜI giữa trận, bib KHÔNG có số, có người ra uống nước rồi vào lại, có người cổ vũ ở biên: `clean` nối theo bậc khoảng mất hình, mất hình càng lâu càng đòi ngoại hình giống chặt. Nối nhầm tệ hơn bỏ sót. Không ai biến mất giữa sân: mất và hiện lại trong sân (cách vạch >= 2m, <= 10s) thì nối theo vị trí, ngoại hình chỉ xếp hạng. Chi tiết + số đo: `docs/en/stitching.md`.
- Mỗi đội 7 người trên sân, thủ môn tính cả. Thủ môn video mẫu KHÔNG mặc bib (áo xanh dương / navy) → `team = -1`; áo có màu nhưng xa màu bib cũng là -1, không ép vào đội.
- Màu đội chỉ tin từ frame cầu thủ đứng tách riêng; thiếu bằng chứng thì `team = -3` (chưa chắc), bước nối quyết định và ghi ngược. Không ép kết luận trên bằng chứng yếu.
- Ánh sáng thay đổi theo vị trí trên sân (vùng tối, chói gần camera) làm ngoại hình đổi nhiều hơn khác biệt giữa hai đồng đội: không dùng ngoại hình một mình để cắt track; mọi ngưỡng đã kiểm tra bằng mắt trên crop.

## Quy tắc
Chi tiết trong `.claude/rules/`:
- `git.md`: quy tắc commit message
- `data-privacy.md`: video, dữ liệu, secret (repo public)
