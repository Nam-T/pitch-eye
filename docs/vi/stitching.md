# Nối track (stitching): cùng một người sau khi mất hình

[English](../en/stitching.md) | Tiếng Việt

`pitch-eye clean` biến track thô của tracker thành từng cầu thủ (`player_track`):

Toàn bộ luồng nằm trong `clean.py` (`clean_tracks`); `cli.py` chỉ ghi file và in kết quả.

```mermaid
flowchart LR
    A[track thô] --> B[bỏ hàng lẻ đầu/đuôi]
    B --> C[cắt chỗ track sống lại sau mất hình]
    C --> D[cắt chỗ tráo sang đội kia]
    D --> E[đội theo phiếu frame đứng riêng<br/>thiếu bằng chứng: chưa chắc]
    E --> F[gộp box trùng]
    F --> G[trả ID gốc khi bị bàn giao<br/>lặp tới 5 vòng]
    G --> H[ngoại hình từ video]
    H --> I[nối theo bậc, tốt nhất trước]
    I --> J{nhìn lại từng mối nối:<br/>trước và sau có cùng ngoại hình?}
    J -- không --> K[gỡ mối nối, cấm cặp đó] --> I
    J -- có --> L[ghi ngược đội + ID cho cả chuỗi]
    L --> M[kho ảnh cầu thủ: học từ chuỗi dài<br/>rà lại từng đoạn, nhận lại mảnh lẻ]
    M --> N[điền vị trí lúc không detect được<br/>cột filled]
    N --> O[làm mượt đường đi<br/>Kalman + RTS]
```

```bash
uv run pitch-eye clean                    # phiên gần nhất, video lấy từ phiên: có so ngoại hình
uv run pitch-eye clean tracks.csv -o out.csv   # đường dẫn tự chọn, không video: chỉ nối mất hình <= 3s
```

## 0. Tracking theo đội (`tracker.py`, trước `clean`)
`pitch-eye detect` chạy YOLO một lần và lưu mọi box trong sân cùng màu thân áo (`outputs/<ngày>/<tên video>/detections.npz`). `pitch-eye track` học hai màu bib từ chính các box đó rồi chạy ByteTrack, chỉ mất vài giây nên có thể chỉnh và chạy lại thoải mái.

ByteTrack thường chỉ ghép theo độ chồng box. Trên video mẫu, khi một track vừa mất hình, nó nhiều lần "sống lại" trên cầu thủ đội kia đứng đúng chỗ đó (giây ~24: track 4 vàng nhảy sang cầu thủ đỏ; giây ~51: track 100 vàng nhảy sang cầu thủ đỏ 13). Vì vậy tracker được sửa thành team-aware:
- Mỗi box có nhãn kit: đội 0, đội 1, không bib (sat <= 0.05, hoặc áo có màu nhưng xa cả hai bib hơn 1.5 x `max_distance`), hoặc không rõ (bóng tối, quay lưng, bị che).
- Mỗi track nhớ 90 phiếu kit gần nhất (~3s). Khi có >= 10 phiếu và >= 80% cùng một kit, kit của track được coi là **đã rõ**.
- Track đã rõ kit **không bao giờ** được ghép với box có kit rõ và khác (ở cả vòng ghép box mạnh và vòng box yếu). Box "không rõ" vẫn ghép được, nên cầu thủ quay lưng hay đứng trong bóng không bị mất ID.

`split.py` vẫn chạy trong `clean` làm lưới an toàn cho các cú nhảy lọt qua (ví dụ track mới chưa đủ phiếu).

## 1. Phân đội (`teams.py`)
k-means 2 cụm trên màu thân áo (Lab a, b). Track chỉ thuộc một đội khi màu **đủ gần** màu bib đội đó (<= 0.6 x khoảng cách giữa hai màu bib). Áo màu khác (thủ môn áo xanh dương) → `team = -1`, không bị ép vào đội gần nhất. Thủ môn cũng là người cần nối, nên gán sai đội làm thủ môn bị đổi ID (hai đoạn khác đội thì không bao giờ nối).

## 1b. Chưa chắc thì chưa kết luận, rồi suy ngược (`split.vote_teams`, `stitch.py`)
Màu đội của một track chỉ được tin từ các frame cầu thủ **đứng tách riêng** (box không chạm ai). Ở video mẫu, lúc 10s cầu thủ đỏ 1 bị ép sát cầu thủ vàng 42: trong 13 frame thì 12 frame đọc ra màu vàng (màu bib của người bên cạnh), chỉ có 1 frame đứng riêng. Hệ thống đã kết luận "đội vàng, ID 41".

Luật (`vote_teams`): đội của track **chỉ** tính từ phiếu kit của các frame đứng riêng (cùng nhãn kit với tracker: đội 0, đội 1, không bib). < 5 phiếu, hoặc kit nhiều nhất < 70% phiếu → `team = -3` (**chưa chắc**); đa số "không bib" → `-1`.

Hai điểm thêm từ trận 20261117:
- **Áo nhạt màu.** Bib đọc ra màu bib ở phần lớn frame đứng riêng (>= 87% với mọi cầu thủ của cả hai trận mẫu). Áo trắng của thủ môn dưới đèn thì nhạt (độ bão hoà ~0.15, không bỏ phiếu) và chỉ ngả vàng ở vài frame, trước đây thành đa số "vàng". Nếu dưới 50% frame đứng riêng của track đọc ra bib nhiều phiếu nhất thì track là **chưa chắc** (`VoteConfig.min_bib_share_of_clear`).
- **Bỏ phiếu lại sau khi trả ID gốc.** ID chưa chắc được nhận lại cầu thủ (mục 3b) giờ có các frame rõ của cầu thủ đó, nên được bỏ phiếu lại. Trước đây 26 frame chen nhau đọc nhầm bib đã nhận lại 54s của một cầu thủ đỏ, vẫn chưa chắc, rồi bị nối vào một cầu thủ vàng.

Trước đây đội lấy từ trung vị màu thân áo của cả track. Cầu thủ chạy qua vùng đèn chói thì bib bạc màu, trung vị rơi xuống "không bib" và video vẽ khung **trắng** cho cầu thủ vàng/đỏ (ở video mẫu: track 159 đỏ, 272 vàng). Theo phiếu, mọi track >= 15s của video mẫu có >= 94% phiếu cho một kit; chỉ hai thủ môn là "không bib".

Track chưa chắc **không bị ép vào đội nào**. Bước nối được phép nối nó theo vị trí với chuỗi của đội bất kỳ, rồi chuỗi đó **ghi ngược** đội và ID của mình cho nó. Một chuỗi không bao giờ chứa cả hai màu bib: nếu trong cùng một vòng nối mà đỏ → chưa chắc → vàng, thì mối nối thứ hai bị bỏ. Track không nối được vào đâu thì giữ -3, video vẽ màu xám kèm nhãn `?<id>`, chờ bước gán tên.

Đã thử và bỏ: cho tracker bỏ qua màu của box đang chạm box khác. Cách này làm mất chặn đổi đội đúng lúc hai người chạm nhau; ở video mẫu, lúc 51s một track đỏ đã đi sang cầu thủ vàng. Tracker vẫn chặn cả lúc chạm nhau; track bị cắt nhầm vì màu bẩn thì được luật trên sửa lại.

## 1c. Hàng lẻ đầu/đuôi (`split.trim_stray_ends`)
ByteTrack đôi khi "hồi sinh" một track đã mất lên một box bất kỳ trong 1–2 frame rồi mất lại. Đầu hoặc đuôi track có <= 3 hàng, tách khỏi phần còn lại >= 0.3s, sẽ bị bỏ. Ở video mẫu, một hàng như vậy ở cuối track của cầu thủ 4 (25.46s, sau 0.8s mất hình) làm track này chồng thời gian với đoạn tiếp theo nên không nối được. Luật này chạm vào 6 track.

## 1d. Track sống lại sau mất hình là đoạn mới (`split.split_at_gaps`)
Khi một track mất hình, ByteTrack giữ nó 2s và có thể "hồi sinh" nó trên **bất kỳ ai** đứng gần chỗ đó, kể cả đồng đội. Ở video mẫu, track 336 mất 0.8s rồi sống lại trên một người khác lúc 100.1s, và người đó mang luôn ID cũ. Vì vậy mọi chỗ track mất hình >= 0.5s đều bị cắt thành đoạn mới. Bước nối sau đó quyết định lại, với đủ bằng chứng vị trí + ngoại hình, xem đoạn sau có phải người cũ không. Nếu đúng người thì đoạn được nối lại ngay (mất hình ngắn, cùng chỗ), nên luật này không làm vỡ chuỗi. Video mẫu có 23 chỗ cắt như vậy.

## 2. Cắt chỗ tráo ID (`split.py`)
Tracker đôi khi nhảy từ người này sang người khác (chen nhau ở khung thành, chạy cắt qua nhau). Mỗi frame của track **bỏ phiếu màu bib** nó thấy (frame chạm box khác, hoặc thân áo ít màu, không bỏ phiếu). Đọc chuỗi phiếu trên **toàn bộ track**; một màu phải giữ liên tục >= 2s (>= 15 phiếu) mới tính là một người; chỗ chuyển hẳn sang màu bib đội kia thì cắt.

Đo trên trận thật:
- Tracker có lần nhảy sang người khác rồi nhảy về mà hai box **không hề chạm nhau**, nên phải đọc cả track chứ không chỉ lúc chạm.
- Lật màu < 2s đều là báo nhầm: đối thủ không được detect chạy qua trước mặt, ánh sáng, box trôi ra cỏ ở cuối track. Tráo thật giữ màu đội kia nhiều giây.
- Phiếu "không bib" bị bỏ: bib trong bóng tối và áo xanh của thủ môn đều lúc trên lúc dưới ngưỡng màu.
- **Không dùng ngoại hình (áo trong) để cắt**: thay đổi lớn nhất trước/sau một lúc rủi ro hóa ra là CÙNG một người chạy từ vùng sáng sang vùng tối. Ánh sáng làm ngoại hình đổi nhiều hơn khác biệt giữa hai đồng đội.

Giới hạn: tráo giữa hai người **cùng đội** chưa cắt được; tráo ngắn < 2s giữ nguyên.

## 3. Gộp box trùng (`duplicates.py`)
Khi có người đi ngang trước mặt cầu thủ, detector lúc vẽ một box to bao cả hai, lúc vẽ box riêng cho cầu thủ, và tracker cấp ID mới cho box thứ hai. Hai ID **thay phiên nhau trên CÙNG một người** (video mẫu: cầu thủ 5 lúc là 5, lúc là 72). Track ngắn (<= 10s), cùng đội, luôn ở gần (trung vị <= 2.5m) một track dài hơn và **hiếm khi có mặt cùng frame** với nó (<= 30% frame) → gộp vào track đó; frame có cả hai thì bỏ box trùng.

Hai đồng đội chạy cạnh nhau thì khác: cả hai được detect trong cùng frame (> 90%), nên không bị gộp. Video mẫu: 4 box trùng (44/72 đo được 11% frame chung, các cặp đồng đội gần nhau 74–100%).

## 3b. Trả về ID gốc khi bị bàn giao (`duplicates.py`, `find_handovers`)
Tracker đôi khi cấp ID mới cho một cầu thủ **trong khi ID cũ vẫn còn sống**, rồi ID cũ tắt và ID mới đi tiếp. Bước nối không bao giờ nối hai đoạn chồng nhau về thời gian, nên trước đây cầu thủ mất luôn ID gốc, còn đoạn mới thì bị nối nhầm vào người khác. Ví dụ ở video mẫu: lúc 34.8s track 147 nhận cầu thủ đang mang ID 42, và chuỗi của cầu thủ 4 "cướp" lấy đoạn đó.

Luật: đoạn B bắt đầu trong lúc A còn sống, A tắt trong vòng <= 2s sau đó, B sống lâu hơn A, cùng đội, và trong lúc cả hai cùng sống thì hai box là một người. Khi đó B **đổi về ID của A**; frame nào có cả hai thì giữ box của ID gốc. Bàn giao nối tiếp (A→B→C) đều về A; mỗi ID nhận/bàn giao nhiều nhất một lần (box trùng nhau nhất thắng).

"Cùng một người" nghĩa là thỏa **một trong ba** điều kiện:

| Cách đo (trung vị lúc cùng sống) | Cùng người (xem ảnh) | Khác người (xem ảnh) | Ngưỡng |
|---|---|---|---|
| Khoảng cách trên sân | 0.07–0.48m | >= 1.2m | <= 0.6m |
| IoU box trên ảnh | 0.49–0.82 | <= 0.32 | >= 0.45 |
| Lệch đỉnh đầu (đơn vị: bề rộng box) | 0.09–0.29 | >= 0.33 | <= 0.25 |

Cần IoU vì ở biên xa, khi chân cầu thủ bị người khác che thì box co lại và điểm chân nhảy đi hàng mét. Ca giây 51 ở video mẫu: cầu thủ 13 lệch 4.3m trên sân nhưng IoU 0.54. Cần đo đỉnh đầu vì có lúc một box chỉ ôm thân trên còn box kia ôm cả chân: IoU thấp, điểm chân lệch xa, nhưng đầu vẫn trùng.

- Đội phải hợp nhau: cùng đội, hoặc một bên "chưa chắc".
- ID **mới** mà đội "chưa chắc" thì không được nhận cầu thủ. Ở video mẫu đó là box ôm hai người (track 120 lúc 27–29s): cho nó nhận ID thì đường đi của cầu thủ bị kéo lệch theo box.
- Bàn giao được tìm lặp lại tới 5 vòng (gộp xong thì tóm tắt track lại rồi tìm tiếp), vì sau khi cắt chỗ sống lại (mục 1d) một cầu thủ có thể qua nhiều lần bàn giao liên tiếp.

## 4. Ngoại hình (`appearance.py`)
Histogram màu Lab của **tay áo trong (phần ngoài bib), quần, tất/ống chân, giày**, bỏ pixel cỏ, cân bằng sáng CLAHE. Lấy mẫu mọi box rõ (không chạm box khác, conf >= 0.5, cao >= 60px) mỗi 5 frame trong **một lượt đọc video**; mỗi track gộp từ 70% crop nét nhất. < 6 crop → không biết ngoại hình.

Đo (cùng người: đầu vs cuối một track dài; khác người: đồng đội cùng bib có mặt cùng lúc):

| Khoảng cách ngoại hình | <= 0.22 | <= 0.30 | <= 0.45 |
|---|---|---|---|
| Giữ được cặp cùng người | 23% | 70% | ~100% |
| Lọt cặp khác người | 0.4% | 6% | 54% |

Đã thử và loại: chuẩn hóa sáng theo màu cỏ (sân cắt sọc), đặc trưng YOLO (AUC ~0.65), model re-ID OSNet/OSNet-AIN có sẵn (AUC ~0.80, kém so màu với góc quay từ trên cao).

## 5. Luật nối (`stitch.py`, mất hình càng lâu càng khắt khe)

| Bậc | Mất hình | Điều kiện | Tình huống |
|---|---|---|---|
| short | <= 3s | cùng đội, chạy kịp (8 m/s + 3m), ngoại hình <= 0.45 nếu biết | bị che, chen nhau; ngoại hình **chặn thay người nhanh** |
| medium | <= 10s | như trên + ngoại hình **bắt buộc** <= 0.30 | mất dấu giữa sân |
| long | không giới hạn | ngoại hình <= 0.22 **và** hơn mọi ứng viên khác >= 0.03 | **ra uống nước rồi vào lại** |

**Không ai biến mất giữa sân.** Thay người và ra uống nước đều diễn ra ở vạch sân. Nếu điểm mất VÀ điểm hiện lại đều cách mọi vạch >= 2m, mất hình <= 10s và chạy kịp tới, thì ngoại hình **không được chặn**, chỉ dùng để xếp hạng ứng viên (link ghi `interior: true`). Video mẫu: cầu thủ quay lưng về camera khi dốc bóng, mất detect 1.5s, ngoại hình đo được 0.48 (vượt ngưỡng chặn 0.45) dù đúng người.

- **Không ai biến mất giữa sân, nhưng cũng không nối mù**: nếu bậc đòi ngoại hình (medium, long) mà một bên chưa đo được ngoại hình, luật giữa sân không được bỏ qua yêu cầu đó. Ở video mẫu, 295 → 348 (mất 10s) từng được nối chỉ nhờ "ở giữa sân", và đó là hai người khác nhau.
- Track "chưa chắc" mà không có ngoại hình chỉ được nối khi mất hình <= 1s và lệch <= 2m. Box ôm hai người lúc 100s (track 349) từng nhảy vào chuỗi của cầu thủ 8 theo cách đó.
- Mỗi bậc ghép một-một theo kiểu **tốt nhất trước** (greedy theo chi phí): cặp chắc nhất được nối trước. Hungarian tối ưu tổng chi phí, nên có lúc đổi một cặp rõ ràng lấy hai cặp đáng ngờ. Ghép chạy trên các chuỗi đã nối ở bậc trước; ngoại hình chuỗi gộp từ mọi đoạn.
- Hai track có mặt cùng lúc không bao giờ bị nối (là hai người).
- Sai số vị trí 3m: ở sát khung thành lưới che chân, điểm chân lệch (thủ môn "đứng sau vạch" -1.2m).
- Track rác: < 1s, hoặc conf trung bình < 0.5, hoặc **ngắn <= 3s mà conf < 0.6**. Ở video mẫu, track ngắn có conf thấp là box ôm hai người cùng lúc (bib vàng và đỏ chung một box). Nối nó vào chuỗi sẽ đưa ID của người này sang người kia (ca cầu thủ 4 lúc 25s). Track ngắn thật (cầu thủ đứng sau lưới) có conf >= 0.65.
- **Người ngoài biên** (cổ vũ, dự bị khởi động): < 50% thời gian trong vạch sân (dung sai 0.5m) → bỏ, ghi vào `sideline_tracks`.

### Nhìn lại (truy vết ngược, `review_chains`)
Nối xong, mỗi mối nối được kiểm tra bằng **toàn bộ** những gì đã thấy: ngoại hình gộp của mọi đoạn **trước** mối nối so với mọi đoạn **sau** nó, trên cả chuỗi. Một đoạn ngắn có thể trông giống nhầm người, nhưng sau 30s quan sát thêm thì hai phía phải giống nhau nếu là một người. Mối nối tệ nhất có khoảng cách > 0.42 thì bị gỡ; cặp đó bị cấm và toàn bộ việc nối chạy lại. Lặp tối đa 5 vòng; các lần gỡ ghi vào `.meta.json` (`reviewed`).

| Trước/sau mối nối (gộp cả chuỗi) | Khoảng cách |
|---|---|
| Cùng người (xem ảnh) | <= 0.35 (một ca ảnh mờ 0.38) |
| Khác người (xem ảnh) | 0.48–0.50 |

Ở lần chạy hiện tại không còn mối nối nào bị gỡ: các lỗi nó từng bắt (nối mù, box hai người) đã bị chặn từ gốc ở các luật trên. Nó vẫn chạy như lưới an toàn.

Nguyên tắc: **nối nhầm tệ hơn bỏ sót**. Nối nhầm gộp số liệu hai người; bỏ sót thì sửa ở bước gán tên thủ công. Ngưỡng medium/long được siết sau khi xem ảnh: mọi link dài đúng người có khoảng cách <= 0.21, một link sai ở 0.254; một link medium sai ở 0.353.

## 6. Kho ảnh cầu thủ (`identity.py`, sau khi nối)
Histogram màu cố định chỉ phân biệt đồng đội ở mức AUC ~0.90, vì ánh sáng ở các vùng sân làm màu của một người đổi nhiều ngang khác biệt giữa hai đồng đội. Nhưng sau khi nối, các chuỗi dài (>= 30s) chính là **album ảnh của từng cầu thủ trong trận này**, chụp từ mọi phía và ở mọi vùng sân. LDA trên các crop đó học ra màu nào phân biệt **đúng những người này**, màu nào chỉ đổi theo ánh sáng/tư thế.

Đo trên video mẫu, mỗi lần che một đoạn 5s của một cầu thủ khỏi album, rồi hỏi "đoạn này là ai trong cả đội" (không dùng vị trí hay thời gian):

| Cách so | AUC | Giữ được cặp cùng người khi chỉ 1% cặp khác người lọt |
|---|---|---|
| Histogram màu (stitch hiện tại) | 0.89 | 47% |
| Gộp theo góc nhìn trước/sau/trái/phải (theo hướng chạy) | 0.89 | — |
| So với crop giống nhất trong kho | 0.89–0.91 | 34–42% |
| So crop cùng vùng sân | 0.90–0.92 | 48–49% |
| **Học từ album của trận (LDA)** | **0.96–0.97** | **64%** |

Đoán người gần nhất: đúng 95.3%. Chỉ nhận khi người gần nhất **rõ ràng** gần hơn người thứ hai (tỉ lệ >= 1.6) và khoảng cách <= 0.20: đúng 99.2% (2 sai / 249), nhận 89% số đoạn.

Lưu theo góc nhìn (trước/sau/trái/phải) **đã thử và không giúp**: chia nhỏ theo góc làm mỗi phần ít ảnh hơn nên nhiễu hơn, và cái giới hạn là đặc trưng màu chứ không phải cách gộp. Học từ album thì giải quyết đúng chỗ đó.

Hai việc, cả hai dùng luật chặt ở trên:
- **Rà ngược**: mỗi đoạn của chuỗi dài được so với album học **không có nó** (cầu thủ còn >= 30 crop). Đoạn nào rõ ràng là người khác thì bị tách ra thành mảnh riêng.
- **Nhận lại người xuất hiện lại**: mảnh lẻ (>= 6 crop) được gán cho cầu thủ trong album nếu rõ ràng là người đó, người đó không có mặt trên sân cùng lúc, và chạy kịp tới (8 m/s + 3m).

### Chưa thay người thì không có người mới (`--no-subs-before SECONDS`)
Đây là thông tin của trận, chỉ người xem mới biết. Ví dụ ở video mẫu, người thay đầu tiên vào sân lúc 2:03 thì truyền `--no-subs-before 123`. Trước mốc đó, mọi mảnh lẻ **phải** là một trong những người đang đá. Mảnh được gán (ghi `roster`) cho người duy nhất / gần nhất trong số những người **có thể** là nó (cùng đội, không có mặt trên sân lúc đó, chạy kịp tới), với ngưỡng nới: khoảng cách <= 0.25, và nếu có nhiều người có thể thì tỉ lệ >= 1.3. Ở mức đó, phép thử không loại trừ ai cũng đúng 98.1%. Thêm hai chặn:
- Trong cả đội, người mảnh này **giống nhất** phải là một trong những người có thể ở đó. Nếu mảnh giống nhất một người đang có mặt trên sân, nó không bị ép vào ai.
- Mảnh "chưa chắc" (box ôm hai người) không bao giờ bị ép.

Video mẫu (`--no-subs-before 123`): mảnh 422 (115.6–122.7s) chỉ có thể là cầu thủ đỏ 13. Ngoại hình khớp (0.16), ảnh xác nhận cùng áo trong tay dài navy và quần tối → gán về 13. Mảnh 449 bắt đầu lúc 122.7s (2:03), áo cam, là người vào thay: giữ ID mới, và 13 rời sân đúng lúc đó.

Video mẫu: rà 67 đoạn, **không đoạn nào bị nhận ra là người khác**. Đây là một kiểm tra độc lập với bước nối, và nó xác nhận các chuỗi. Không có `--no-subs-before`, mảnh 422 giống cầu thủ 13 nhất (khoảng cách 0.16) nhưng tỉ lệ chỉ 1.39 < 1.6, nên vẫn để riêng. `.meta.json` ghi mọi lần tách/nhận lại ở `identifications`.

## 6a. Track nhảy sang đồng đội (`swaps.py`, khi có `--no-subs-before`)
Hai đồng đội lướt qua nhau và ByteTrack đôi khi mang ID từ người này sang người kia. Bib cùng màu nên mục 2 không thấy. Ở 20261117 lúc 84.1s, track 158 nhảy 2.6m sang một đồng đội, và hai cầu thủ đổi ID cho nhau tới hết trận.

Ứng viên: mọi lần hai đồng đội áp sát (< 2.5m cùng frame) và mọi cú nhảy **kéo dài** của một track (trung vị vị trí 0.3s sau so với trước lệch >= 1.5m), ghép với từng đồng đội có mặt trong vòng 2.5m quanh chỗ tiếp đất trong 2s trước đó (track riêng của đồng đội đã mất từ 1.5s trước). Chỉ cắt khi, trong không gian nhận diện của mục 6:
- track sau trông khác track trước (tối đa 10s mỗi bên): >= 0.25. Cùng một track, hai nửa 10s ở trận đó: trung vị 0.09, phân vị 95 là 0.21, lớn nhất 0.28; lần tráo: 0.41;
- và giống đồng đội: gần đồng đội hơn 1.5 lần so với chính nó lúc trước (lần tráo: 0.21 so với 0.41).

Khi một bên không có crop rõ (đông người ở biên xa), cú nhảy kéo dài được cắt chỉ dựa vào hình học, và chỉ khi cả hai đầu cho thấy có hai người: track của đồng đội kết thúc không quá 2s trước cú nhảy (track kia chiếm chỗ), và một track mới cùng đội bắt đầu trong vòng 1s, cách chỗ cú nhảy rời đi không quá 2.5m (có người nhận lại cầu thủ bị bỏ lại), với ít nhất 0.5s track sau cú nhảy. Có crop ở cả hai bên thì vẫn để ngoại hình quyết định. Phần 2 của 20261117: hai lần cắt như vậy. Lúc 5.4s một track nhảy 4.5m trong 0.3s từ một cầu thủ vàng sang đồng đội vừa mất hình ở đó 0.4s trước, và một track mới bắt đầu 0.3s sau ở chỗ nó rời đi; không cắt thì tên hai cầu thủ bị tráo cả phần. Lúc 153.7s một box ôm cả cầu thủ đỏ và vàng nhảy 7m sang một cầu thủ vàng.

Cắt ở cú nhảy chân lớn nhất, phần sau thành track mới, và danh sách đóng (6b) quyết định nó là ai. Ở 20261117: một lần cắt, đúng chỗ. ID được đánh lại khi một đường đổi (đường giữ ID của người chiếm phần lớn nó): sau lần sửa này số của hai cầu thủ đổi cho nhau cả trận, nên file tên phải đổi theo.

Cú nhảy kéo dài giữa hai kiểu trang phục cũng bị cắt (`find_kit_jumps`), bất kể crop nói gì: ít nhất 3s ở một bên có tối đa 20% số hàng mặc bib, và bên kia ít nhất 60%. Phiếu bib (mục 2) không cắt "không bib" sang "bib", vì bib trong bóng tối có lúc đọc thành không bib; nhưng nhiều giây liền ngay trước một cú nhảy thì không phải bóng tối. Phần 4 của 20261117, 362s: một track đứng 18s ở vạch khung thành như thủ môn áo xanh đen (0.02-0.13 thân áo có màu), nhảy 10m rồi theo một cầu thủ vàng (0.6-0.9) trong 50s; không cắt thì đường đi của cầu thủ vàng đó không nhận được nó (chồng 3s với mảnh trước của người đó) và hai cầu thủ vàng bị tráo tới hết phần.

## 6b. Danh sách đóng: đúng số người trên sân (`roster.py`, `--no-subs-before`)
Bước nối chỉ nối khi chắc, nên mảnh chưa chắc thành ID mới: trận 5:45 ngày 20261117 còn 58 ID cho 14 người. Khi không ai vào thay trước `--no-subs-before`, số người đã biết (6 bib mỗi đội, 2 thủ môn), và mọi mảnh thấy trước mốc đó được chia cùng lúc thành đúng chừng ấy người.

```mermaid
flowchart LR
  A[các mảnh sau nối + kho ảnh] --> B[nhóm: đội 0 x6, đội 1 x6, thủ môn x2<br/>mảnh chưa chắc áo nhạt vào nhóm thủ môn]
  B --> C[chi phí để mảnh b đi sau mảnh a<br/>thời gian không phủ + tốc độ cần + ngoại hình]
  C --> D[Hungarian: K đường đi phủ các mảnh<br/>mảnh có thể trỏ về chính nó: bị bỏ]
  D --> E[đúng K ID mỗi nhóm]
```

Mỗi nhóm là bài toán phủ đường đi chi phí nhỏ nhất với đúng K đường, giải một lần bằng bài toán gán (`scipy.optimize.linear_sum_assignment`, < 1s với vài trăm mảnh):

| Chi phí | Giá trị | Lý do |
|---|---|---|
| thời gian một cầu thủ không được phủ | 0.05 / s | bỏ một mảnh mất đúng độ dài của nó, nên mảnh dài được giữ |
| cầu thủ thấy lần đầu sau đầu trận / lần cuối trước cuối trận (> 2s) | 1.0 | không ai vào hay ra: thiếu khoản này thì hai mảnh của một người đặt ở hai chỗ trống tốn bằng nối lại |
| cầu thủ không bao giờ thấy | thời gian không phủ + 2.0 | tệ hơn vào rồi ra |
| tốc độ cần qua khoảng mất hình | 0.2 x quãng đường / tầm với | tầm với = 8 m/s x (khoảng + 0.6s) + 3m; xa hơn: không thể |
| ngoại hình | khoảng cách trong không gian nhận diện (mục 6) | mảnh < 20 crop thì nhìn qua cả chuỗi của nó; không biết: 0.15 |

- Hai đầu mảnh là trung vị vị trí trong 0.3s đầu / cuối: box đầu và cuối của track hay bị cắt, từng làm lệch một đầu tới 4m và khiến mảnh 45s "không với tới".
- Hai mảnh của một người được chồng nhau tối đa 1s (tracker tạm có hai box); frame cả hai cùng có thì giữ box tin cậy hơn (`one_box_per_player`). Không cho chồng thì một mảnh 38s bị bỏ vì chồng 0.1s.
- Mảnh không hợp với người nào thì **bị bỏ**, không thành ID mới. Ở 20261117: 24 mảnh, 124s, các mảnh dài là người đi dọc biên xa (y ≈ 30.7m, không bib).

- Mảnh vẫn chưa chắc đội mà áo có màu (box ôm hai người) cũng bị bỏ: danh sách không có ai là nó.

20261117 (5:45, không thay người): 58 ID → 14 cầu thủ (6 + 6 + 2) + 3 box chưa chắc ngắn, không lúc nào quá 6 người một đội trên bản đồ; đã kiểm tra bằng mắt 14 crop mỗi người rải khắp trận.

### Thay người (`--sub ĐỘI@THỜI_GIAN`)
Một lần thay người đổi danh sách theo cách đã biết: một người của đội đó ra, một người vào. `--sub 0@1:18.5` (mỗi lần thay một cờ; đội theo số `clean` in ra, thời gian tính trong video này) cho biết danh sách suốt cả video, và mỗi lần thay thêm vào bài toán phủ của đội đó:

- một điểm kết thúc ở lúc thay: một đường đi được dừng ở đó (người ra);
- một điểm bắt đầu ở lúc thay: một đường đi được bắt đầu ở đó (người vào). Đường đi từ điểm bắt đầu của lần thay này tới điểm kết thúc của lần thay sau là người vào rồi lại ra.

```mermaid
flowchart LR
  K[đầu trận] -->|x6| P[các đường đi của đội 0]
  S1[thay người lúc t: vào] --> P
  P -->|x6| E[cuối video]
  P --> S2[thay người lúc t: ra]
```

Mốc người xem đưa chỉ gần đúng, và người ra sân hay mất hình dưới chân camera trước đó, nên đường đi được dừng / bắt đầu ở bất kỳ đâu trong ±15s (`sub_window_s`): thời gian không phủ tính từ mốc đã cho, trong cửa sổ không tính phí vào/ra. Với người ra sân thì không tính phí ra sân chút nào, chỉ tính thời gian không phủ: ở phần 6 của 20261117 một cầu thủ vàng mất hình lần cuối 31s trước mốc đã cho, và khi còn phí đó, đường đi của họ kết thúc bằng một mảnh 17s của đồng đội để tới gần mốc hơn. Ai ra, ai vào là do bài toán phủ quyết: các mảnh của họ thôi nối được với nhau (ngoại hình, vị trí) ở đúng lúc đó.

Người đã đá trước đó trong ngày rồi vào lại giữ ID cũ: `--sub 0@3:32=254` cho đường đi bắt đầu ở lần thay đó là cầu thủ 254, và `clean` chép tên của mọi ID trùng với video trước (không chỉ người được mang sang), còn người vào lại sau khi nghỉ cả video trước thì lấy tên từ video gần nhất trước đó trong ngày có tên họ, nên tên và tổng ngày đi theo.

Bước điền (mục 7) chỉ giữ vị trí một người trong lúc danh sách cho họ trên sân: người đã ra không được giữ sau lần thấy cuối, người vào không được giữ trước lần thấy đầu.

Bước kho ảnh (mục 6) chỉ ép mảnh lẻ vào người đang đá trước cửa sổ của lần thay đầu tiên.

### Video tiếp theo của cùng trận (`--after NGÀY/VIDEO`, mặc định: chương GoPro trước)
GoPro chia một lần quay dài thành nhiều chương (GX01xxxx, GX02xxxx, ...): chương sau bắt đầu đúng lúc chương trước kết thúc, cùng những người trên sân. `clean` của GX023494 tự tìm phiên GX013494 cùng ngày (`session.previous_chapter`; `--after` chỉ định phiên khác, `--no-after` tắt) và, khi danh sách đóng, mang cầu thủ của nó sang (`carry.py`):

- những người có trên sân ở frame cuối: ID, màu bib (đội bib ghép theo màu, số đội khác nhau giữa các video), vị trí đo được cuối cùng, và ngoại hình các crop rõ trong cả video đó (đọc từ video gốc); người đã ra sân cũng được giữ, làm gallery;
- mỗi người mở đầu một đường đi từ đầu trận của nhóm mình: chi phí tới mảnh đầu tiên là một mối nối từ chỗ và dáng vẻ lần cuối thấy họ (khoảng mất hình, tầm với, ngoại hình), không bao giờ tính phí vào sân: họ đã ở trên sân, thấy muộn chỉ là mất hình;
- đường đi giữ ID của họ ở video trước, và `names.json` của phiên này nhận tên họ (và tên đội).

```mermaid
flowchart LR
  P[GX013494 frame cuối<br/>14 người: ID, vị trí, crop] --> R[danh sách GX023494<br/>đường đi đầu trận bắt đầu từ họ]
  R --> I[cùng ID + tên ở cả hai video]
```

Không có bước này, mỗi video đánh số lại cầu thủ, và mảnh ngắn ở ngay đầu video có thể vào nhầm đồng đội: ở 20261117, 6s đầu của hai cầu thủ đỏ bị chéo (một người bị che 6s), và mấy giây đầu của hai cầu thủ vàng cũng vậy. Có bước này, mọi người được mang sang bắt đầu cách chỗ họ kết thúc không quá 0.4m (hai người không detect được ở chỗ nối: lần thấy đầu cách 4-6m, sau 1-4s), và crop của cả 14 người khớp phần 1.

20261117, phần 2 (8:52): mốc người xem đưa trễ 48s so với video này (khoảng cách giữa hai mốc, 172s, khớp với một người ra ở biên gần lúc 78.2s và một người ra + một người vào lúc 251.5s, cách nhau 173s), nên dùng `--sub 0@78.5 --sub 0@251.5`. 636 track ID → 16 cầu thủ: 6 + 6 + 2 đá từ đầu và 2 người vào thay. Đội đỏ: người mặc áo trong navy ra lúc 78s, người áo và quần trắng vào lúc 80s; người tay áo trắng, giày cam ra lúc 248s, người áo cam chuyển màu tay xanh vào lúc 251s. Đã kiểm tra bằng mắt 12 crop mỗi cầu thủ đỏ. Dùng nguyên mốc người xem đưa thì cửa sổ trượt cả hai lần thay và bài toán phủ nối nhầm người.

#### Nhãn gallery: mỗi mảnh là ai, theo video trước
Mối nối chỉ so hai mảnh kề nhau, nên một đường đi có thể trôi dần từ một cầu thủ sang đồng đội trông giống. Cầu thủ của video trước (tất cả, kể cả người đã ra) làm gallery, và mỗi mảnh có ít nhất 20 crop của riêng nó được so với gallery, trong không gian nhận dạng chỉ học từ cầu thủ của video trước. Không học từ chuỗi của chính video này: các chuỗi đó có thể còn lẫn hai người trông giống nhau, và ở phần 6 của 20261117 không gian học từ chúng để các mảnh của một cầu thủ vàng quần đỏ không có nhãn (không gian học từ video trước đặt chúng cách đúng người 0.08-0.10, gần hơn bất kỳ ai khác ít nhất 3.8 lần). Mối nối giữa các mảnh vẫn dùng không gian của chính trận, vốn biết cả những người mới vào ở video này: so trong không gian của video trước thì hai người mới của phần 2 bị tráo.

| Người gần nhất | Người gần thứ hai | Nhãn |
|---|---|---|
| ≤ 0.12 | xa hơn ≥ 1.5 lần | người đó |
| ≤ 0.20 | xa hơn ≥ 2.5 lần | người đó (crop mờ hoặc thiếu sáng) |
| ≥ 0.22, ở đội có người mới vào (`--sub` không có `=ID`), từ cửa sổ thay người đó trở đi | | người mới |
| còn lại | | không nhãn |

Nối hai mảnh khác nhãn, hoặc bắt đầu đường đi của người được mang sang (hay người vào lại, `=ID`) trên mảnh của người khác, tốn `mismatch_cost` (2.0, bằng một khoảng mất hình 40s).

20261117, phần 3 (8:52, `--sub 1@2:18.5 --sub 0@3:32.5=254`; một người ngoài không mặc bib đi tới camera lúc 3:29-3:51 bị bỏ như mảnh không khớp cầu thủ nào). Không có nhãn: hai cầu thủ vàng quần đỏ, và hai người tay áo trắng, bị chéo ở 15s và 316s. Có nhãn nhưng chỉ một ngưỡng 0.17 cho "người mới": hai mảnh mờ của cầu thủ đỏ vào lại (cách chính người đó 0.18-0.19) bị gắn là người mới, đường đi của người đó đứt, và từ 315s người đó bị tráo với một đồng đội. Mảnh đúng cách người của nó 0.04-0.20 và, khi trên 0.12, gần hơn mọi người khác ít nhất 2.5 lần; mảnh của người mới cách 0.23-0.37 và nhiều nhất 2.2 lần: bảng trên tách được hai nhóm. 659 track ID → 16 cầu thủ, mỗi người đã kiểm 12 crop.

#### Sửa cả đường đi (`_repair`)
Bài toán phủ chỉ so hai mảnh kề nhau, nên nhãn không chặn được một đường đi trôi qua các mảnh không có nhãn: một mảnh 10s quá ít crop, hay một người vào thay mà không ai báo, không giống ai trong gallery. Sau bài toán phủ, mọi cặp đường đi trong một nhóm được thử hoán đổi: một đoạn của đường này (từ một mảnh tới mảnh khác, hoặc tới hết) đổi chỗ cho các mảnh của đường kia trong cùng khoảng thời gian, nếu cả hai đường vẫn khả thi và tổng chi phí giảm. Hai đường có thể được cắt ở hai thời điểm khác nhau, miễn là cả hai vẫn nối được. Chi phí là phần bài toán phủ phải trả cho mỗi đường (từ cầu thủ mang sang hoặc lần thay người, các mối nối, tới điểm kết thúc) cộng `mismatch_cost` cho mỗi mảnh có nhãn nằm trên đường của người khác, nên gallery giờ tác động lên cả đường đi. Mỗi đường giữ điểm bắt đầu của nó (cầu thủ mang sang, hoặc lần thay người mà người đó vào sân): mảnh đầu mới vẫn phải hợp với điểm đó. Hai đuôi đổi chỗ thì mang theo điểm kết thúc, nên ai ra ở lần thay nào (hay ở lại sân) cũng có thể đổi.

Ngoài ra, một mảnh dài (60+ hàng) trong chuỗi bib mà tối đa 30% số hàng mặc bib được xếp vào nhóm thủ môn: bước nối đã gắn 3 phút cuối của thủ môn áo trắng vào chuỗi của một cầu thủ đỏ (0.14-0.22 có màu; mảnh bib cỡ đó trong ngày không bao giờ dưới 0.50, thủ môn không bao giờ trên 0.24), và danh sách đóng giao chúng cho cầu thủ đỏ đó.

20261117, phần 4 (8:52, `--sub 1@1:18 --sub 0@4:14=4`: một cầu thủ vàng ra cho người mới vào; cầu thủ đỏ vào lại ở phần 3 ra lần nữa, và người đã ra ở phần 2 vào lại). 686 track ID → 16 cầu thủ. Cả ba cách sửa trên (nhảy trang phục, mảnh nhạt màu, sửa đường đi) đều cần: thiếu chúng thì thủ môn áo trắng thành cầu thủ đỏ từ 326s và hai cầu thủ vàng bị tráo từ 352s. Lần chạy đầu chỉ có lần thay đội đỏ: người mới (cách mọi người trong gallery 0.33-0.39, không có nhãn) bị coi là cầu thủ vàng đã ra, điều mà bước sửa đường đi không thấy được; khi đưa thêm lần thay đội vàng, đường đi tách ra ở 81s. Đã kiểm 12 crop mỗi người.

20261117, phần 6 (8:52, `--sub 1@0:20=513 --sub 1@5:20=13 --sub 0@7:13=254`: ba người đã nghỉ vào lại sân). 665 track ID → 17 cầu thủ. Bài toán phủ hai lần cho nhầm cầu thủ vàng ra sân: một người quần đỏ (thấy lần cuối ở 10s, rồi bị che 17s) bị cho ra lúc 0:20 thay vì người trông giống đi ra ở vạch lúc 25s, và từ 5:20 các mảnh của người thứ nhất bị gán cho người vào lại, còn người ra sân vẫn chạy tiếp. Cần ba thay đổi: nhãn gallery trong không gian của video trước (trong không gian của chính trận các mảnh này không có nhãn), đổi đuôi mang theo điểm kết thúc với điểm cắt khác nhau trên hai đường, và không tính phí ra sân cho người ra (thấy lần cuối 31s trước mốc). Phần 3-5 chạy lại không đổi; ở phần 2, 15s của một cầu thủ đỏ trước lúc ra, trước đây bị bỏ, nay được giữ. Đã kiểm 12 crop mỗi người.

## 7. Không ai biến mất khỏi bản đồ (`fill.py`)
Cầu thủ đang trên sân không thể biến mất, nhưng detector thì nhấp nháy: bị đồng đội che, chạy vào điểm mù dưới chân camera, mờ khi chạy nước rút. Nếu để trống, mọi số liệu (thời gian trên sân, quãng đường, heatmap, đội hình) sẽ hiểu là "không đá". `clean` thêm một hàng cho mỗi frame bị thiếu, với cột `filled`:

| `filled` | Nghĩa | Vị trí |
|---|---|---|
| 0 | detect được | đo |
| 1 | giữa hai lần thấy cùng một người | nội suy thẳng; quãng đường chạy bị tính **thiếu** chứ không bịa thêm |
| 2 | trước lần thấy đầu / sau lần thấy cuối, khi trận cho biết người đó đang đá (`--no-subs-before`) | giữ vị trí gần nhất đã biết: chỉ biết là có trên sân, không biết ở đâu |

Không điền:
- Mất hình > 20s mà lúc mất lẫn lúc hiện lại đều cách vạch <= 2m: coi là ra ngoài (uống nước).
- Track "chưa chắc" (box ôm hai người).
- Hàng giữ vị trí (2) không bao giờ làm một đội có quá 6 người mặc bib (hai thủ môn ở nhóm không bib) và ưu tiên người xuất hiện sớm nhất. Ở video mẫu, người vào thay được thấy lần đầu lúc 122.7s, trước mốc 123s, nên nếu không có ràng buộc này thì người đó bị "giữ" từ đầu trận.

Hàng điền có `track_id = -1`, `confidence = 0`, **không có box ảnh**. Video vẽ chúng thành chấm **rỗng** trên bản đồ và không vẽ box. `--no-fill` để tắt.

Video mẫu (`--no-subs-before 123`): thêm 6971 hàng (~3.9 phút-người). Trước 2:03, **mọi frame có đủ 6 + 6 người mặc bib và 2 thủ môn**. Sau 2:03, cầu thủ đỏ 1 (thấy lần cuối lúc 119.8s) không được điền nữa, vì sau lúc thay người thì không còn biết chắc ai trên sân. Nhiều nhất là cầu thủ 1 (43s điền giữa, phần lớn ở điểm mù gần camera) và cầu thủ 2 (30s).

## 8. Đường đi mượt như người thật (`smooth.py`)
Vị trí lấy từ đáy box, mà box rung vài pixel mỗi frame. Ở biên xa, 1px ~ 0.15m. Đo trên video mẫu, so với trung vị trượt:

| Vùng (m tính từ biên gần camera) | 0–15 | 15–20 | 20–25 | 25–30 |
|---|---|---|---|---|
| Rung (90th percentile) | 0.08–0.10m | 0.22m | 0.37m | 0.62m |

3.5% bước giữa hai frame liên tiếp ứng với > 10 m/s, 1% với > 21 m/s: không ai chạy nhanh vậy. Có cả bước nhảy hàng mét khi box lỡ ôm chân người bên cạnh.

Mỗi cầu thủ được chạy qua bộ lọc Kalman vận tốc không đổi + làm mượt Rauch-Tung-Striebel (nhìn cả trước lẫn sau):
- Nhiễu đo tăng theo khoảng cách tới camera: 0.06m + 0.00045 · y².
- Gia tốc giới hạn ở mức σ 4 m/s²: người tăng tốc, giảm tốc, đổi hướng một cách liên tục.
- Vị trí không thể tới được (Mahalanobis² > 16) bị bỏ qua. Nếu 10 lần đo liên tiếp cùng chỉ một chỗ mới, đó là cầu thủ thật sự ở đó: bộ lọc bắt đầu lại.
- Frame không detect được (`filled`) lấy ước lượng đã làm mượt: đường cong thay cho đường thẳng.

Kết quả trên video mẫu: không còn bước nào > 10 m/s (nhanh nhất 8.7 m/s, ngang một pha nước rút). Ở vùng gần camera, đường mượt lệch điểm đo trung vị 0.06m (95%: 0.23m). Thử σ gia tốc từ 1.5 đến 6: đều không có bước > 10 m/s, 4 bám sát nhất mà vẫn mượt. CSV giữ vị trí gốc ở `x_m_raw` / `y_m_raw` và thêm `speed_mps` (tốc độ đã làm mượt). `--no-smooth` để tắt.

## Đọc kết quả
`clean` in các lần cắt, số ID mỗi đội, **số người tối đa cùng lúc** (6 người mặc bib/đội; hai thủ môn ở nhóm không bib; vượt quá kéo dài = gán nhầm đội hoặc box trùng) và số link theo bậc. Cột `team`: 0/1 = đội, -1 = không bib, -3 = chưa chắc (không nối được vào chuỗi nào). Cột `filled` (mục 7) phân biệt vị trí đo được với vị trí suy ra. `.meta.json` lưu `filled_rows`, `splits`, `duplicates`, `handovers`, `links` (`gap_s`, `distance_m`, `appearance`, `tier`, `interior`), `reviewed` (mối nối bị gỡ khi nhìn lại), `revivals_cut`, `stray_rows_dropped`, `junk_tracks`, `sideline_tracks`. CSV có cột `source_track` (track gốc trước khi cắt).

Video mẫu (2 phút, `--no-subs-before 123`): 182 track → **18 ID cho 15 người** (14 người đá từ đầu + 1 người vào thay lúc 2:03). Mỗi người đá từ đầu giữ **một ID suốt trận**: 12 chuỗi phủ 0–128.5s (cầu thủ 29 từ 6s), cầu thủ đỏ 13 tới 122.7s (rời sân lúc thay người), cầu thủ đỏ 1 tới 119.8s; hai thủ môn mỗi người một ID. Người vào thay là 449. **Không đội nào có lúc quá 6 người.**

Kiểm tra bằng mắt: mỗi ID một crop mỗi 3s (~600 crop), kèm ảnh rộng ở các lúc đáng ngờ. **Không có crop nào là người khác** với chủ ID. Các ca từng sai đều đúng: giây 10 (đỏ 1 từng thành "41 vàng"), 24s, 30s, 47s (đỏ 6 từng thành 1, một cầu thủ vàng nhận nhãn 6), 51s, 100s.

Còn lại (không sai người, chỉ chưa đủ chắc để nối):
- 3 đoạn "chưa chắc" (`?44` 9.7–11.9s, `?120` 27–29s, `?349` 97–101.5s, tổng ~7.5s) là box ôm hai người, vẽ màu xám.
- Tính theo thời gian xuất hiện: ~99.5% (1560/1568 giây-người) nằm trong chuỗi đúng ID của người đó; phần còn lại là 3 đoạn "?" ở trên.
- Đoạn mất detect hẳn (ví dụ 12.5–18s ở góc xa không có box nào) để trống.

## Kiểm tra bằng mắt
Số liệu không thay được việc xem ảnh: khi đổi ngưỡng, cắt crop hai bên mỗi link / mỗi lần cắt và xem. Mọi ngưỡng ở đây đã được chỉnh theo cách đó.
