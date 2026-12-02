# Data & privacy rules (repo public)

- Không commit video, frame trích xuất, dữ liệu tracking thật hoặc model weights. Đã chặn trong `.gitignore` (`data/`, `videos/`, `outputs/`, `runs/`, `*.mp4`, `*.pt`, ...).
- Video quay cầu thủ là dữ liệu cá nhân: lưu ở storage riêng tư, không đưa link công khai vào code hay README.
- Không hardcode secret (API key, token). Dùng biến môi trường và `.env` (đã ignore), chỉ commit `.env.example`.
