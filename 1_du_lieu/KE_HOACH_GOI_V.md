# Kế hoạch gói V: một vision transformer học toàn mạng trên bài toán 24 lớp

Viết ngày 29/12/2026, **trước khi chạy notebook 12**, khi đã biết mọi kết quả của các gói trước. Gói này trả lời ý được hai trong ba bản góp ý cho bản thảo v16 nêu ra: thí nghiệm thứ hai mới chỉ có mạng tích chập.

Dữ liệu: gói `bd1ea6036a60c50c` (33.981 ảnh). Cách chia, tập train, ảnh chấm và trọng số giữ nguyên như gói C+D (`1_du_lieu/goi_cd/`, mã `5758812ea28d52e7`). Không chia lại, không chọn lại ảnh chấm.

## 1. Câu hỏi

Một vision transformer học toàn mạng có được ảnh họ hàng nâng điểm như các mạng tích chập không?

## 2. Các lượt huấn luyện

- **Mạng:** DeiT-S/16, tức ViT-S/16 (22 triệu tham số), trọng số học có nhãn trên ImageNet-1K, không chưng cất (`deit_small_patch16_224-cd65a155.pth`). Chọn mạng này vì cỡ gần với ConvNeXt-Tiny và cũng chỉ học trước trên ImageNet-1K, nên khác biệt chính là kiến trúc. ViT-B/16 và Swin-Tiny quá chậm cho số giờ GPU còn lại.
- **Cách học:** y như cách học mới của gói C+D, gọi lại đúng hàm cũ: ảnh 224 × 224, 24 lớp, 15 epoch, lô 32, AdamW, tốc độ học 10⁻³ cho lớp cuối và 10⁻⁴ cho phần thân, weight decay 10⁻⁴, tăng cường ảnh, epoch đầu tăng dần rồi giảm theo cosin, trọng số lớp theo tần suất, luôn lấy epoch cuối. Không dò siêu tham số.
- **Hạt giống:** 3000 + số cách chia, như gói C+D.
- **Số lượt:** mỗi cách chia hai lượt (tập train 1 và tập train 2), chạy lần lượt từ cách chia 0 đến 9.

## 3. Dừng khi nào

Người dùng chỉ còn khoảng 2 giờ GPU, nên có thể không đủ mười cách chia.

- Notebook tự dừng theo **đồng hồ**, không theo điểm số: chỉ mở một cách chia khi còn đủ giờ cho cả hai lượt của nó.
- Phân tích dùng mọi cách chia có đủ hai lượt. Không bỏ cách chia nào vì điểm lạ.
- Nếu phiên đứt vì lỗi máy thì được chạy tiếp. Đã phân tích rồi thì **không chạy thêm** cách chia nào.
- Năm cách chia đầu (0 đến 4) là một lần chia năm phần trọn vẹn, nên mỗi ảnh nằm trong phần test đúng một lần.

## 4. Cách tính

- **Số chính của gói này:** mức tăng Macro-F1 của DeiT-S/16 trên mọi cụm test (22 lớp), tính y như gói C+D, trên các cách chia đã xong. Khoảng 95% rút lại cụm và cách chia 10.000 lần. Luôn kèm khoảng *t* hiệu chỉnh.
- Kèm theo: điểm khi có và khi không có ảnh họ hàng; mức tăng trên ảnh liên quan; phần trăm lỗi mất đi; mức tăng sau khi gộp về tươi/hỏng; hiệu giữa hai tập train trên ảnh đối chứng.
- **So với mạng khác:** tính lại mức tăng của ResNet18, ConvNeXt-Tiny và MobileNetV2 trên **đúng các cách chia đó**, rồi lấy hiệu theo từng cách chia, kèm khoảng *t* hiệu chỉnh. Chỉ mô tả, không phải giả thuyết.
- Thứ hạng: số cách chia mà DeiT-S/16 hơn ConvNeXt-Tiny và ResNet18, khi có và khi không có ảnh họ hàng.

## 5. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Ghi số cách chia đã xong và lý do (hết giờ GPU). Ghi rõ gói này làm sau khi đã biết kết quả khác. Số chính của thí nghiệm thứ hai vẫn là trung bình ResNet18 và ConvNeXt-Tiny; không trộn DeiT-S/16 vào |
| Từ 5 cách chia, khoảng 95% và khoảng *t* đều trên 0 | "Một vision transformer học toàn mạng cũng được ảnh họ hàng nâng điểm", nêu trong tóm tắt hoặc kết luận |
| Từ 5 cách chia, khoảng 95% trên 0 nhưng khoảng *t* chứa 0 | Như trên, thêm "chưa chắc" |
| Từ 5 cách chia, khoảng 95% chứa 0 | "Chưa thấy ảnh hưởng ở vision transformer", nêu trong tóm tắt, và kết luận chỉ nói cho mạng tích chập |
| 3 hoặc 4 cách chia | Báo số của từng cách chia và khoảng *t*, gọi là kết quả bước đầu, không đưa vào tóm tắt |
| Dưới 3 cách chia | Chỉ ghi trong kho mã. Giữ câu ở phần hạn chế rằng chưa thử vision transformer học toàn mạng |
| Mức tăng khác hẳn mạng tích chập | Nói lớn hơn hay nhỏ hơn bao nhiêu trên cùng cách chia. Không giải thích nguyên nhân như một kết quả |
| Điểm của DeiT-S/16 thấp hơn mạng tích chập | Nói thẳng, và nhắc rằng cách học không được chỉnh riêng cho mạng này |

DeiT-S/16 chỉ học trước trên ImageNet-1K. Dù kết quả ra sao, bài vẫn phải ghi là chưa thử mạng lớn hay mạng học trước trên dữ liệu lớn hơn.

Mọi phép tính khác là thăm dò và phải ghi rõ.
