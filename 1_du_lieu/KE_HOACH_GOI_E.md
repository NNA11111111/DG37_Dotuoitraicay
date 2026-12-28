# DG37, gói E: kế hoạch dò lại ảnh trùng, chốt trước khi chạy

Lập ngày 25/12/2026. Lúc lập **đã biết** mọi kết quả huấn luyện, kết quả hai lượt soát bằng mắt và phép đo ngược trong `KIEM_GOP_Y_v4.md`. **Chưa** có kết quả nào của cách dò mới trên ảnh thật; mới thử trên ảnh tự vẽ.

Từ lúc notebook 6 chạy trên Kaggle thì **không sửa tệp này và không sửa `dg37_do_trung.py`**. Mã của cả hai được ghi trong kết quả.

## 1. Câu hỏi

1. Cách dò mới bắt được bao nhiêu phần trăm ảnh trùng, và nhận nhầm bao nhiêu?
2. Các cặp nối nhờ mã băm có bao nhiêu phần trăm được xác nhận là cùng một ảnh?
3. Train sạch của thí nghiệm 1 còn sót bao nhiêu ảnh trùng với ảnh được chấm?
4. Nếu chỉ tính trên ảnh đã kiểm thì mức tăng là bao nhiêu?

## 2. Cách dò

Dữ liệu: 33.981 ảnh của gói `bd1ea6036a60c50c`. Các tệp mà tên cho biết cùng một ảnh gốc thì gộp thành một **nhóm tên**.

**Chọn cặp để so.** Theo độ giống của đặc trưng DINOv2 ViT-S/14, và không lấy cặp cùng nhóm tên:
- 10 nhóm tên giống nhất với mỗi ảnh, trong cả kho ảnh;
- 3 nhóm tên giống nhất với mỗi ảnh được chấm, trong từng tập train của từng lần chia;
- mọi cặp chỉ nối nhờ mã băm (79.002 cặp);
- 300 cặp đã soát bằng mắt, và các cặp biết trước đáp án ở mục 3.

**So một cặp.** Thử 48 góc xoay, có và không lật gương, 7 cỡ từ 0,68 đến 1,47 lần và mọi độ dịch; lấy cách khớp nhất rồi chỉnh kĩ thêm. Hai chiều được co giãn lệch nhau tối đa 8%. Sau đó chia ảnh thành ô 13 × 13 điểm (ảnh có cạnh dài 160 điểm) và tính hệ số tương quan của chi tiết trong từng ô. Chỉ lấy ô có chi tiết ở ít nhất một ảnh. **Điểm** là trung bình các ô. Phần chung phải đạt ít nhất 35%.

## 3. Đặt ngưỡng tự động

Các nhóm tên được chia đôi ngẫu nhiên theo mã băm của tên. **Nửa 0** chỉ để đặt ngưỡng, **nửa 1** chỉ để chấm máy dò.

Ngưỡng là điểm thấp nhất thỏa cả hai điều kiện trên nửa 0, và không thấp hơn 0,5:
- tối đa **0,1%** cặp *khác loại quả* lọt qua (10.000 ảnh ngẫu nhiên, mỗi ảnh ghép với ảnh giống nhất thuộc loại quả khác; chắc chắn khác ảnh);
- tối đa **1%** cặp *xa giờ* lọt qua (cặp do DINOv2 chọn, cùng ở bộ A, cùng loại và nhãn, chụp cách nhau trên 10 phút). Loại cặp này gần như chắc chắn khác ảnh: trong 26 cặp ảnh gốc cách nhau trên 10 phút mà mã băm nối, không cặp nào có mã gần trùng (pHash tối đa 2 và dHash tối đa 4).

**Bản chặt** để thử độ vững: tối đa 0,05% cặp khác loại quả và 0,5% cặp xa giờ.

## 4. Chấm máy dò, chỉ trên nửa 1

- Bắt được bao nhiêu phần trăm bản xoay, dịch, lật, nhiễu của bộ A so với bản gốc.
- Bắt được bao nhiêu phần trăm trong 3.000 ảnh của bộ B và C do máy tự biến dạng (xoay góc bất kì, lật, dịch tới 15%, cắt còn 70–100%, đổi cỡ, đổi sáng, nén JPEG). Báo hai số: chỉ bước so, và trọn quy trình (ảnh gốc phải nằm trong 10 nhóm giống nhất).
- Nhận nhầm bao nhiêu phần trăm cặp khác loại quả và cặp xa giờ.
- Cặp chụp cách nhau tối đa 60 giây được coi là cùng ảnh bao nhiêu phần trăm: chỉ mô tả, vì không biết đáp án.

## 5. Tính lại

Hai ảnh **có liên quan** nếu cùng nhóm tên, hoặc nhóm tên của chúng có ít nhất một cặp được xác nhận. Chỉ nối một bước, **không nối bắc cầu tiếp**.

- **Còn sót:** phần trăm ảnh liên quan (và ảnh đối chứng) mà train sạch vẫn có ảnh liên quan theo cách mới.
- **Số chính của gói E:** mức tăng Macro-F1 trung bình bốn cấu hình, có trọng số như cũ, trên **ảnh đã kiểm**. Ảnh liên quan phải có ảnh liên quan được xác nhận trong train rò và không có trong train sạch; ảnh đối chứng không có ở cả hai bên.
- Kèm theo: mức tăng riêng trên ảnh liên quan và đối chứng, ResNet18 học toàn mạng, phép đo ngược, bản chặt, và mức tăng khi chỉ bỏ ảnh còn sót.
- Khoảng 95%: 10.000 lần rút lại cụm cũ và các lần chia, như số chính của bài.
- Dùng dự đoán đã có. Không huấn luyện lại.

## 6. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Báo đủ mục 4 và 5. Số chính của bài vẫn là 0,64 theo kế hoạch cũ; số của gói E đứng cạnh và ghi là làm sau khi biết kết quả huấn luyện |
| Bắt được dưới 90% bản xoay và dịch của bộ A, hoặc dưới 80% ảnh tự biến dạng (trọn quy trình, tính riêng B và C) | Nói máy dò chưa đủ tốt để kết luận train sạch có sạch không |
| Còn sót tối đa 5% ảnh liên quan | "Gần như sạch theo máy dò này". Không viết "sạch hoàn toàn" |
| Còn sót trên 5% đến 20% | Nói còn sót một phần, nêu số ở mục 3.4 và phần hạn chế |
| Còn sót trên 20% | Nêu ngay trong tóm tắt rằng train sạch vẫn rò |
| Mức tăng trên ảnh đã kiểm có khoảng tin cậy chứa 0 | Nói rõ trong tóm tắt và kết luận |
| Phần lớn cặp khác nhãn hoặc khác loại quả không được xác nhận | Nói các cụm lẫn đó chủ yếu do nối nhầm |

Cách dò mới có thể coi hai tấm chụp liền nhau, gần như y hệt, là một ảnh. Khi đó phải nói rõ là "cùng ảnh hoặc gần như cùng ảnh".

Nếu notebook hết giờ, các cặp bị bỏ là cặp ít quan trọng nhất (chỉ thuộc 10 nhóm giống nhất trong cả kho). Báo số cặp bị bỏ.

Cụm mới (tên tệp cộng với cặp được xác nhận trong cùng loại quả) chỉ dùng cho thí nghiệm sau, nếu có, và thí nghiệm đó phải có kế hoạch riêng.
