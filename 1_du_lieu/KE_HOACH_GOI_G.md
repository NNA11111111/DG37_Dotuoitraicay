# Kế hoạch gói G: huấn luyện trên cách chia thông thường, mạng nhẹ, hạt giống thứ hai

Viết ngày 26/12/2026, **trước khi chạy notebook 9**, khi đã biết mọi kết quả của các gói trước. Gói này trả lời ba ý trong hai bản góp ý cho bản thảo v9 (`4_ban_thao/gop_y/KIEM_GOP_Y_v9.md`).

Dữ liệu và cách chia giữ nguyên: gói `bd1ea6036a60c50c` (33.981 ảnh), mười cách chia của Thí nghiệm 1 (`3_ket_qua/notebook_3/chia.npz`) và mười cách chia của Thí nghiệm 3 (`1_du_lieu/goi_cd/`, mã `5758812ea28d52e7`). Không chia lại, không chọn lại ảnh chấm.

## 1. Câu hỏi

- **a.** Điểm "thông thường" trong bài ghép từ hai mô hình. Nếu huấn luyện thẳng trên cách chia ngẫu nhiên thông thường thì điểm là bao nhiêu, và tổng độ lệch tách ra thế nào?
- **b.** Một mạng nhẹ, hay dùng trong ngành, có bị rò rỉ ảnh hưởng không? Thứ hạng các mạng có đổi không?
- **c.** Đổi hạt giống huấn luyện thì mức tăng dao động bao nhiêu? Mức tăng thay đổi thế nào qua các epoch?

## 2. Các lượt huấn luyện: 100 lượt

| Phần | Tập train | Cấu hình | Số lượt |
|---|---|---|---|
| G1 | Mọi ảnh ngoài phần test của Thí nghiệm 1 (khoảng 27.180 ảnh) | 5 cấu hình của Thí nghiệm 1, cách học cũ | 50 |
| G2 | Mọi ảnh ngoài phần test của Thí nghiệm 3 (khoảng 27.180 ảnh) | ResNet18, 24 lớp, cách học mới | 10 |
| G3 | Hai tập train của Thí nghiệm 3 | **MobileNetV2**, 24 lớp, cách học mới | 20 |
| G4 | Hai tập train của Thí nghiệm 3 | ResNet18, 24 lớp, cách học mới, **hạt giống khác** | 20 |

- Mọi thứ khác y như cũ: 15 epoch, lô 32, AdamW, tốc độ học 10⁻³ và 10⁻⁴, tăng cường và lịch học như gói C+D, trọng số ImageNet-1K bản V1, luôn lấy epoch cuối. Không dò siêu tham số.
- Hạt giống: G1 là 1000 + số cách chia, G2 và G3 là 3000 + số cách chia (như cũ), G4 là 4000 + số cách chia.
- MobileNetV2 giữ dropout 0,2 có sẵn trước lớp cuối.
- G2, G3 và G4 lưu dự đoán trên phần test ở epoch 1, 2, 3, 5, 8, 11 và 15. Các epoch giữa **chỉ để xem đường đi**, không dùng để chọn mô hình.
- Hết giờ giữa chừng thì chạy tiếp lần sau. Phần nào chưa đủ mười cách chia thì chưa phân tích.

## 3. Cách tính

### a. Điểm thông thường đo trực tiếp (G1)

Với từng cấu hình và từng cách chia, dùng mô hình học trên tập train thông thường (gọi là "mô hình thường"):

- *F*ảnh: Macro-F1 trên mọi ảnh test. *F*cụm: mỗi cụm một ảnh. *F*chấm: ảnh chấm của Thí nghiệm 1, giữ trọng số cũ.
- Tổng độ lệch đo thẳng: *G* = *F*ảnh − điểm sạch cũ. Tách: *R* = *F*ảnh − *F*cụm; *M* = *F*cụm − *F*chấm; phần còn lại *Δ'* = *F*chấm − điểm sạch cũ.
- *Δ'* khác Δ = 0,64 của bài ở một điểm: tập train thường có nhiều hơn khoảng 3.700 ảnh. Vì vậy báo thêm chênh lệch trên ảnh đối chứng, để thấy phần do nhiều ảnh hơn.
- Xóa ảnh trùng khỏi test: *F*ảnh trừ điểm trên các ảnh test không có ảnh cùng cụm trong tập train thường.

**Số chính của phần này:** hiệu giữa *F*ảnh đo thẳng và *F*ảnh ghép trong bài, trung bình bốn cấu hình.

### b. Mạng nhẹ (G3)

**Số chính của phần này:** mức tăng Macro-F1 của MobileNetV2 trên mọi cụm test, tính y như Thí nghiệm 3 (22 lớp, ảnh chấm và trọng số cũ). Kèm theo: khoảng *t* hiệu chỉnh, mức tăng trên ảnh liên quan, phần trăm lỗi mất đi, điểm sau khi gộp về tươi/hỏng.

Thứ hạng ResNet18, ConvNeXt-Tiny, MobileNetV2 khi có và khi không có ảnh liên quan: báo số cách chia mà thứ tự từng cặp mạng giữ nguyên hoặc đảo.

### c. Hạt giống và epoch (G3, G4)

- Mức tăng của ResNet18 với từng hạt giống, trung bình hai hạt giống, và độ lệch chuẩn do hạt giống (độ lệch chuẩn của hiệu hai mức tăng cùng cách chia, chia cho √2).
- Mức tăng và phần trăm lỗi mất đi trên ảnh liên quan ở từng epoch đã lưu, cho MobileNetV2 và ResNet18 hạt giống mới.

### d. Thí nghiệm 3, cách chia thông thường (G2)

*F*ảnh của ResNet18 24 lớp đo thẳng, trừ điểm khi không có ảnh liên quan của Thí nghiệm 3. Đặt cạnh số ghép trong bài.

**Khoảng tin cậy:** 95%, rút lại cụm và cách chia 10.000 lần, như các gói trước.

## 4. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Báo đủ mục 3. Số chính của bài vẫn là 0,64, số của Thí nghiệm 3 vẫn là 1,72. Bảng 4 dùng số **đo thẳng**; số ghép chuyển sang phụ lục. Ghi rõ gói này làm sau khi đã biết kết quả khác |
| Khoảng 95% của hiệu (mục 3a) nằm trọn trong ±0,5 điểm | "Cách ghép trước đây cho kết quả gần như đo thẳng" |
| Khoảng đó vượt ±0,5 điểm | Nói thẳng cách ghép chưa đủ chính xác, và nêu hiệu |
| *R*, *M*, *Δ'* hoặc phần "xóa khỏi test" đo thẳng dẫn tới kết luận khác bài | Sửa kết luận theo số đo thẳng, kể cả ý "xóa ảnh trùng làm giảm điểm nhiều hơn tác hại thật" |
| MobileNetV2: khoảng 95% không chứa 0 | "Mạng nhẹ cũng bị ảnh hưởng", nêu số; nếu khoảng *t* chứa 0 thì nói thêm là chưa chắc |
| MobileNetV2: khoảng 95% chứa 0 | "Chưa thấy ảnh hưởng ở mạng nhẹ", nêu trong tóm tắt |
| Thứ hạng đảo ở ít nhất một cặp mạng, tính theo điểm trung bình | Nêu cặp nào, bao nhiêu cách chia. Không viết "chọn nhầm mô hình" nếu đảo ở dưới 8 trên 10 cách chia |
| Hai hạt giống cho mức tăng khác nhau hơn 0,5 điểm | Nêu trong phần hạn chế, và dùng độ lệch chuẩn do hạt giống khi bàn về khoảng tin cậy |
| Đường theo epoch | Chỉ mô tả. Không suy ra điều gì cho lần học dài hơn 15 epoch |

Mọi phép tính khác là thăm dò và phải ghi rõ.
