# Data & privacy rules (repo public)

- Không commit video, frame trích xuất, dữ liệu tracking thật hoặc model weights. Đã chặn trong `.gitignore` (`data/`, `videos/`, `outputs/`, `runs/`, `*.mp4`, `*.pt`, ...).
  - Ngoại lệ duy nhất: demo cho README trong `docs/media/` (video output trận 20261011/GX043492, chủ repo đã cho phép đăng 2026-12-03). Chỉ video đã render (box + ID), không kèm tên cầu thủ. Video khác phải được cho phép riêng.
- Video quay cầu thủ là dữ liệu cá nhân: lưu ở storage riêng tư, không đưa link công khai vào code hay README (trừ demo ở trên).
- Không hardcode secret (API key, token). Dùng biến môi trường và `.env` (đã ignore), chỉ commit `.env.example`.
