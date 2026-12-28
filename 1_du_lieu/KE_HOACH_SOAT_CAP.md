# DG37, gói A: kế hoạch soát 300 cặp ảnh bằng mắt, chốt trước khi có người xem ảnh

Lập ngày 25/12/2026, sau khi đã biết mọi kết quả huấn luyện, **trước** khi có người xem cặp ảnh nào.

Từ lúc người đầu tiên bắt đầu bấm thì **không sửa tệp này và không đổi danh sách cặp**. Trang bấm và tệp kết quả đều ghi mã của tệp này (16 ký tự đầu của SHA-256).

## 1. Câu hỏi

1. Trong các ảnh được chấm mà máy nói "có ảnh gần giống trong train rò", bao nhiêu phần trăm là đúng?
2. Train sạch còn sót bao nhiêu ảnh liên quan tới ảnh được chấm?
3. Các cặp nằm ngay ngoài ngưỡng mã băm có phải là cùng một ảnh không?
4. Các cặp nối ảnh tươi với ảnh hỏng là một ảnh bị gán hai nhãn, hay là nối nhầm?

## 2. Các cặp

Lấy từ dữ liệu thí nghiệm chia ngẫu nhiên (33.981 ảnh, mã gói `bd1ea6036a60c50c`). Chọn ngẫu nhiên bằng `2_kaggle/ma_nguon/chon_cap_soat.py`, hạt giống 371.

| Nhóm | Số cặp | Lấy từ đâu |
|---|---|---|
| L. Liên quan | 110 | Các ảnh khác nhau từng được chấm ở mức "chỉ gần giống" và có ảnh nối thẳng trong train rò. Cặp gồm ảnh đó và ảnh train rò có tổng khoảng cách pHash + dHash nhỏ nhất, ở lần chia đầu tiên ảnh được chấm |
| S. Còn sót | 100 | Mọi ảnh khác nhau từng được chấm, ghép với ảnh giống nhất theo DINOv2 trong train **sạch**, ở lần chia đầu tiên ảnh được chấm. Chia bốn mức độ giống: từ 0,98 (30 cặp), 0,95–0,98 (35), 0,90–0,95 (25), dưới 0,90 (10) |
| N. Ngoài ngưỡng | 40 | Cặp có khoảng cách pHash đúng 6 và dHash tối đa 8 mà nằm ở hai cụm khác nhau. Mỗi cặp cụm lấy nhiều nhất một cặp ảnh |
| H. Hai nhãn | 30 | Cặp được nối nhờ mã băm, cùng loại quả, một ảnh tươi một ảnh hỏng. Mỗi cụm lấy nhiều nhất một cặp |
| K. Kiểm người xem | 20 | 10 cặp chắc chắn cùng một ảnh (ảnh gốc của bộ A và bản xoay hoặc bản dịch của nó, biết nhờ tên tệp); 10 cặp chắc chắn khác nhau (cùng loại quả, cùng nhãn, một ảnh bộ A, một ảnh bộ C, chọn ngẫu nhiên) |

## 3. Người xem trả lời gì

Mỗi cặp chọn một trong bốn:

1. **Cùng một ảnh**: cùng một tấm chụp, có thể bị xoay, lật, cắt, dịch, đổi cỡ, đổi sáng, thêm nhiễu.
2. **Cùng quả, ảnh khác**: cùng quả hoặc cùng nhóm quả ở cùng chỗ, nhưng là tấm chụp khác.
3. **Khác nhau**: quả khác.
4. **Không chắc.**

Trang bấm không cho biết cặp thuộc nhóm nào, tên tệp, nhãn hay độ giống. Mỗi người xem có một thứ tự xáo riêng. Nên có hai người xem, không trao đổi trước khi cả hai xong. Người xem không mở tệp `soat_cap_khoa.csv` trước khi xong.

## 4. Cách tính

- **Nhóm L, N, H:** tỉ lệ "cùng một ảnh" và tỉ lệ "cùng một ảnh hoặc cùng quả", kèm khoảng Wilson 95%.
- **Nhóm S:** tỉ lệ cho từng mức độ giống, rồi cộng có trọng số theo số ảnh thật ở mỗi mức. Khoảng 95% lấy từ 10.000 lần mô phỏng, mỗi mức một phân phối Beta(số có + 0,5; số không + 0,5).
- **"Không chắc"** được tính là "không". Báo thêm số khi tính là "có".
- **Nhóm K:** người xem cần đúng ít nhất 18 trên 20. Nếu thấp hơn thì vẫn báo kết quả nhưng phải nói rõ điều này trong bài.
- **Hai người xem:** báo tỉ lệ đồng ý và hệ số kappa trên bốn lựa chọn. Cặp nào hai người chọn khác nhau thì xem lại cùng nhau và chốt một đáp án; số chính dùng đáp án đã chốt, kèm số của từng người. Nếu chỉ có một người xem thì ghi rõ là một người.

## 5. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Báo đủ số của cả bốn nhóm, thay câu "not reviewed by eye" |
| Nhóm L có nhiều cặp sai | Nói mức tăng ở ảnh liên quan bị pha loãng, vì một phần ảnh không có bản nào trong train thật |
| Nhóm S có nhiều cặp còn sót | Nói train sạch vẫn còn rò, nên mức tăng thật nhiều khả năng lớn hơn số đo được |
| Nhóm S gần 0 | Nói chưa thấy còn sót đáng kể ở ảnh giống nhất. Không nói "train sạch hoàn toàn", vì chỉ xem một ảnh giống nhất |
| Nhóm H chủ yếu "khác nhau" | Nói cụm lẫn nhãn là do nối nhầm |
| Nhóm H chủ yếu "cùng một ảnh" | Nói bộ dữ liệu có ảnh bị gán hai nhãn |

Không đổi cách gom cụm, không chạy lại huấn luyện chỉ vì kết quả này. Nếu muốn làm vậy thì phải lập kế hoạch mới.
