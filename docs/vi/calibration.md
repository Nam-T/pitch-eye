# Calibration: click mốc sân

[English](../en/calibration.md) | Tiếng Việt

Calibration là bước cho tool biết **mỗi pixel trong ảnh ứng với vị trí nào trên sân (mét)**, đồng thời sửa méo ống kính GoPro. Chỉ cần làm **một lần cho mỗi lần đặt camera**. Các video quay cùng buổi, camera không bị xê dịch, dùng chung một file `calibration.json`.

```mermaid
flowchart LR
  A[Đặt camera] --> B[pitch-eye calibrate<br/>click mốc 1 lần]
  B --> C[calibration.json]
  C --> D[Phân tích video 1]
  C --> E[Phân tích video 2...]
```

## Thuật ngữ: near / far, left / right

Tên mốc đặt theo vị trí **so với camera**. Camera đứng ở một bên sân, ngang vạch giữa:

- **near** = gần camera, ở **phía dưới** ảnh
- **far** = xa camera, ở **phía trên** ảnh
- **left / right** = bên trái / phải **trong ảnh**

## Sơ đồ mốc (nhìn từ trên xuống, cùng hướng với ảnh)

```
                    sideline_far (biên dọc phía xa)
   corner_far_left ─────────────── halfway_far ─────────────── corner_far_right
        │                               │                               │
        │                               │                               │
   goal_left_post_far                   │                     goal_right_post_far
   ┃  KHUNG THÀNH TRÁI          center_spot ●           KHUNG THÀNH PHẢI  ┃
   goal_left_post_near                  │                     goal_right_post_near
        │                               │                               │
 goal_line_left                    halfway_line                  goal_line_right
 (biên ngang trái)                 (vạch giữa sân)               (biên ngang phải)
        │                               │                               │
   corner_near_left ────────────── halfway_near ────────────── corner_near_right
                    sideline_near (biên dọc phía gần)
                                   📷 CAMERA
```

## Hai loại mốc: vạch và điểm

| | Vạch (line) | Điểm (point) |
|---|---|---|
| Là gì | **Cả một đường kẻ** trên sân | **Một vị trí** cụ thể, thường là chỗ hai vạch gặp nhau hoặc chân cột khung thành |
| Ký hiệu trong cửa sổ | `[L]` | `[P]` |
| Cách click | **5–10 điểm rải dọc theo vạch**, chỗ nào trên vạch cũng được, rải hết chiều dài nhìn thấy | **Đúng 1 lần**, vào chính vị trí đó. Cửa sổ tự nhảy sang mốc tiếp theo |
| Để làm gì | Đo vạch bị cong bao nhiêu trong ảnh, từ đó **tính độ méo ống kính** | Cho tool biết chính xác một tọa độ trên sân |

Ví dụ: `sideline_far` là **cả vạch** biên phía xa, còn `corner_far_left` là **một điểm**, chỗ `sideline_far` gặp `goal_line_left`.

## Bảng giải nghĩa

### Vạch

| Tên | Tiếng Việt | Tọa độ trên sân |
|---|---|---|
| `sideline_far` | Đường biên dọc phía xa camera | y = 30m |
| `sideline_near` | Đường biên dọc phía gần camera | y = 0m |
| `goal_line_left` | Đường biên ngang bên trái (khung thành trái đứng trên vạch này) | x = 0m |
| `goal_line_right` | Đường biên ngang bên phải | x = 50m |
| `halfway_line` | Vạch giữa sân | x = 25m |

### Điểm

| Tên | Tiếng Việt | Tọa độ (x, y) |
|---|---|---|
| `corner_far_left` | Góc sân phía xa, bên trái | (0, 30) |
| `corner_far_right` | Góc sân phía xa, bên phải | (50, 30) |
| `corner_near_left` | Góc sân phía gần, bên trái | (0, 0) |
| `corner_near_right` | Góc sân phía gần, bên phải | (50, 0) |
| `halfway_far` | Đầu xa của vạch giữa sân | (25, 30) |
| `halfway_near` | Đầu gần của vạch giữa sân | (25, 0) |
| `center_spot` | Chấm giữa sân (nếu có kẻ) | (25, 15) |
| `goal_left_post_near` | Chân cột khung thành trái, cột gần camera | (0, 13.2) |
| `goal_left_post_far` | Chân cột khung thành trái, cột xa camera | (0, 16.8) |
| `goal_right_post_near` | Chân cột khung thành phải, cột gần camera | (50, 13.2) |
| `goal_right_post_far` | Chân cột khung thành phải, cột xa camera | (50, 16.8) |

Tọa độ trong bảng tính cho sân mặc định 50 × 30m, khung thành 3.6m. Hệ tọa độ: **x** chạy dọc sân, 0 ở biên ngang trái. **y** chạy ngang sân, 0 ở biên dọc gần camera.

## Với vị trí camera hiện tại cần click gì

Khung thành dựng dưới chân camera che mất **đoạn giữa của biên dọc gần**. Nhưng do ống kính méo kiểu thùng (barrel), **hai đầu biên gần cong lên và lọt vào góc dưới bên trái và góc dưới bên phải ảnh**. Nên click `sideline_near` ở hai góc đó: đây là **mốc duy nhất giữ đúng tỉ lệ cho nửa sân gần camera**, nơi cầu thủ chạy rất nhiều. Các mốc điểm của biên gần (`corner_near_*`, `halfway_near`) thì không nhìn thấy. Cửa sổ click xếp các mốc biên gần xuống cuối danh sách.

| # | Mốc | Việc cần làm |
|---|---|---|
| 1 | `sideline_far` | Click 5–10 điểm dọc vạch |
| 2 | `goal_line_left` | Click 5–10 điểm |
| 3 | `goal_line_right` | Click 5–10 điểm |
| 4 | `halfway_line` | Click 5–10 điểm |
| 5–7 | `corner_far_left`, `corner_far_right`, `halfway_far` | Click nếu thấy rõ, không thì nhấn `n` |
| 8 | `center_spot` | **Chỉ click khi sân có kẻ chấm.** Sân hiện tại không có chấm giữa sân, nên nhấn `n`. Đoán bằng mắt sẽ làm kết quả kém đi |
| 9–12 | 4 chân cột khung thành | **Bắt buộc click cả 4**, đúng chỗ chân cột chạm đất (không phải đỉnh cột) |
| 13 | `sideline_near` | Click các điểm trên đoạn vạch lộ ra ở **góc dưới bên trái và góc dưới bên phải** ảnh |
| 14–16 | `corner_near_*`, `halfway_near` | Bị che, **bỏ qua** |

**Vì sao chân cột khung thành bắt buộc?** Khi thiếu biên gần, các vạch còn lại chỉ cho biết vị trí phía xa sân. Tool không đo được chiều rộng sân nếu không có một mốc nằm ở giữa sân. Chân cột khung thành gần (y = 13.2m) chính là mốc đó.

**Vì sao góc sân không bắt buộc?** Tool tự tính góc từ chỗ hai vạch giao nhau. Ví dụ đã có `sideline_far` và `goal_line_left` thì suy ra được `corner_far_left`. Chỉ click góc khi thấy rõ. Nếu góc tối, bị khuất, hoặc lẫn với vạch của sân bên cạnh, bỏ qua sẽ an toàn hơn.

## Chạy calibration

```bash
uv run pitch-eye calibrate <video> --at 10
```

`--at 10` nghĩa là lấy frame ở giây thứ 10. Nên chọn lúc ít người đứng che vạch.

**Click được tự lưu.** Mỗi lần click, undo hay xoá, tool ghi ngay vào `outputs/<ngày>/<tên video>/calibration.clicks.json`. Nếu tool lỗi, hoặc bạn thoát giữa chừng, chỉ cần chạy lại đúng lệnh trên là các click cũ được nạp lại. Muốn bỏ hết click và làm lại từ đầu thì thêm `--fresh`. File tự lưu này bị xoá sau khi lưu thành công bằng `s`.

### Phím tắt trong cửa sổ

| Phím | Tác dụng |
|---|---|
| Click chuột trái | Thêm điểm cho mốc đang chọn |
| `n` / `p` | Sang mốc tiếp theo / quay lại mốc trước |
| `u` | Xoá click cuối của mốc đang chọn |
| `c` | Xoá toàn bộ click của mốc đang chọn |
| `f` | Fit: tính calibration và vẽ đường sân (màu vàng) đè lên ảnh |
| `o` | Bật / tắt lớp đường sân |
| `t` | Xem ảnh nhìn từ trên xuống (top-down) |
| `s` | Lưu và thoát (phải nhấn `f` trước) |
| `q` / `Esc` | Thoát, không lưu |

Góc trên bên phải có **kính lúp** phóng to vùng quanh con trỏ để click chính xác. Chữ trong cửa sổ không dấu vì OpenCV không hiển thị được tiếng Việt.

### Kiểm tra kết quả

Sau khi nhấn `f`:

- **Đường vàng phải trùng với vạch trắng thật** trên sân. Lưới xanh là các ô 5m.
- Terminal in ra sai số **theo mét trên sân** (số px để trong ngoặc chỉ để tham khảo):
  - `Error on pitch: RMS ...m`: sai số trung bình. **Dưới khoảng 0.5m là tốt.**
  - Sai số của từng mốc: mốc nào lớn bất thường thì có thể đã click nhầm. Chọn lại mốc đó, nhấn `c` để xoá rồi click lại.
  - **Đánh giá theo mét, đừng theo pixel.** Ở gần camera 1m chiếm nhiều pixel, ở xa thì rất ít. Ví dụ lệch 12px ở biên gần chỉ khoảng 0.06m, còn lệch 11px ở góc xa đã khoảng 1.8m.
  - Ở biên xa, **1px tương ứng khoảng 0.12–0.16m** theo chiều dọc sân, ở giữa sân khoảng 0.05m, ở biên gần khoảng 0.02m. Vì vậy các mốc ở góc xa luôn có sai số theo mét lớn hơn. Đây là giới hạn của góc quay, không phải lỗi click.

Sau khi lưu (`s`), tool tạo thêm các file:

| File | Nội dung |
|---|---|
| `outputs/<ngày>/<tên video>/calibration.json` | Kết quả calibration cùng các click đã lưu |
| `outputs/<ngày>/<tên video>/calibration_overlay.jpg` | Ảnh gốc vẽ đè đường sân và lưới |
| `outputs/<ngày>/<tên video>/calibration_topdown.jpg` | Ảnh nhìn từ trên xuống: vạch phải thẳng, sân phải ra hình chữ nhật |
| `outputs/<ngày>/<tên video>/calibration_mask.png` | Vùng sân (màu trắng), dùng để loại người ở các sân bên cạnh |

## Sửa kích thước sân, fit lại không cần click lại

Kích thước sân mặc định là **50 × 30m, khung thành 3.6m**, khai báo ở `DEFAULT_PITCH` trong `src/pitch_eye/calibration/pitch.py`. Có thể ghi đè từng giá trị bằng flag `--length`, `--width`, `--goal-width`.

Thứ tự ưu tiên: **flag trên lệnh** → **giá trị trong file đã lưu** → **`DEFAULT_PITCH`**.

```bash
# Đo lại thấy khung thành 4m: fit lại từ click đã lưu, không mở cửa sổ
uv run pitch-eye refit --goal-width 4 --video <video>

# Mở lại cửa sổ để click thêm hoặc sửa, giữ các click trong file đã lưu
uv run pitch-eye calibrate <video> --at 10 --resume

# Bỏ hết click cũ, làm lại từ đầu
uv run pitch-eye calibrate <video> --at 10 --fresh
```

## Khi kết quả không tốt

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Báo `Need at least 4 reference points` | Thiếu mốc | Click đủ 4 chân cột khung thành, và mỗi vạch ít nhất 2 điểm |
| Đường vàng khớp ở giữa ảnh nhưng lệch ở hai mép | Méo SuperView mạnh ở mép | Click thêm điểm trên các vạch **sát mép ảnh**. Lần sau quay chế độ **Linear** |
| Sai số chân cột khung thành lớn (vài mét) | Kích thước khung thành sai, hoặc click vào đỉnh cột thay vì chân cột | Đo lại rồi `refit --goal-width ...`, hoặc click lại đúng chân cột |
| Một vạch lệch hẳn | Click nhầm sang vạch của sân bên cạnh | Chọn vạch đó, nhấn `c` để xoá rồi click lại |
| Báo `distortion NOT fitted`, hoặc chỉ có `k1, k2, kx` | Chưa đủ click cho mô hình méo đầy đủ (cần ít nhất 21 ràng buộc: mỗi mốc điểm tính 2, mỗi click trên vạch tính 1) | Click thêm điểm trên các vạch, khoảng 10 điểm mỗi vạch |
| Một mốc điểm lệch gần 1m dù click trông đúng | Mốc không có dấu kẻ thật (ví dụ `center_spot` khi sân không kẻ chấm) | Bỏ mốc đó: chọn mốc, nhấn `c` |

## Gợi ý cho lần quay sau

- Quay chế độ **Linear** thay cho SuperView để ít méo hơn.
- Dời khung thành đang dựng dưới chân camera để thấy được biên dọc gần.
- Nếu camera bị xê dịch giữa các video thì phải calibration lại.

## Mô hình méo ống kính

Tool tự chọn mô hình theo số click có được:

| Số ràng buộc | Tham số méo | Ghi chú |
|---|---|---|
| Từ 21 trở lên | `k1, k2, k3, kx, kx2` | Đầy đủ, hợp với SuperView. `k3, kx2` bị giữ gần 0 trừ khi dữ liệu thật sự cần, để tránh "học vẹt" |
| Từ 15 trở lên | `k1, k2, kx` | Méo thùng cộng kéo giãn ngang cơ bản |
| Ít hơn | không | Chỉ dùng homography |

Mô hình này được chọn bằng kiểm tra chéo trên click thật (bỏ ra từng mốc rồi đo sai số) và trên dữ liệu giả lập. Từng thử cho tâm ống kính tự do, nhưng cho ra nghiệm vô lý về vật lý nên đã loại.
