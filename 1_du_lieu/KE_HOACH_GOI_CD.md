# DG37, gói C+D: kế hoạch chốt trước khi huấn luyện

Lập ngày 25/12/2026. Lúc lập **đã biết** mọi kết quả cũ: 24 lượt đầu, 190 lượt Gói 1 (mức tăng chính 0,64 điểm) và gói E. **Chưa** huấn luyện lượt nào của gói này. Cách chia mới chỉ được chỉnh theo số đếm ảnh và số cụm, không theo điểm số nào.

Từ lúc notebook 7 chạy trên Kaggle thì **không sửa tệp này, `dg37_goi_cd.py` và các tệp trong `goi_cd/`**. Mã của chúng được ghi vào từng lượt chạy.

## 1. Câu hỏi

1. Khi bài toán khó hơn (24 lớp) và mạng học toàn bộ theo cách thường dùng, ảnh trùng làm Macro-F1 cao lên bao nhiêu?
2. Mức đó có khác bài toán 2 lớp không?
3. Có tăng cường ảnh và lịch học thì mức đó có đổi không?

## 2. Dữ liệu và cụm mới

33.981 ảnh của gói `bd1ea6036a60c50c`, đã bỏ ảnh trùng từng byte. Dùng cụm mới lấy từ gói E, **không dùng cụm mã băm cũ**, vì gói E cho thấy phần lớn cặp chỉ nối nhờ mã băm không được xác nhận.

- **Liên quan chắc chắn:** cùng nhóm tên tệp, hoặc hai nhóm tên có một cặp đạt điểm từ **0,8** trong cùng loại quả. Chỉ nối một bước.
- **Cụm (có thể liên quan):** nối bắc cầu mọi nhóm tên có cặp đạt điểm từ **0,5** trong cùng loại quả. Được 8.331 cụm, lớn nhất 1.147 ảnh.

Hai ngưỡng này được chọn sau khi thấy kết quả gói E. Dùng ngưỡng thấp để dọn tập train, ngưỡng cao để gọi một ảnh là "có ảnh trùng". Máy dò vẫn có thể bỏ sót, nên không gọi tập train là "sạch hoàn toàn".

## 3. Cách chia

Chia ngẫu nhiên 5 phần trong từng nhóm (loại quả, nhãn), làm 2 lần, được **10 cặp chia**. Trong mỗi cặp:

- **Cụm đủ điều kiện:** chỉ có một loại quả và một nhãn, có ảnh test, và ít nhất một ảnh test có ảnh liên quan chắc chắn trong train ngẫu nhiên.
- Bỏ khỏi diện chọn cụm chiếm trên 5% ảnh train của nhóm. Chọn ngẫu nhiên 2/3 số cụm còn lại, xếp theo cỡ, ghép đôi, rồi tung đồng xu để tách thành hai nửa **T** và **X**.
- **Train 1** giữ ảnh của nửa T và bỏ nửa X. **Train 2** làm ngược lại. Hai train bằng nhau tuyệt đối về số ảnh và số cụm trong từng nhóm (22.455 đến 22.649 ảnh).

**Ảnh đem chấm**, mỗi cụm một ảnh, chọn theo mã băm:

- **Liên quan** (T và X, khoảng 1.250 ảnh mỗi cặp chia): mỗi ảnh có một model đã học ảnh liên quan với nó và một model chưa.
- **Đối chứng** (khoảng 1.000 ảnh): cụm nằm trọn trong test, không train nào có ảnh cùng cụm.

Khác Gói 1 ở chỗ dùng **cả hai chiều** ngay từ đầu, nên lệch chung giữa hai tập train tự triệt tiêu. Mã cách chia: `5758812ea28d52e7`.

## 4. Bốn cấu hình, mọi mạng đều học toàn bộ (80 lượt)

| Tên | Mạng | Số lớp | Cách học |
|---|---|---|---|
| `r18_2_tho` | ResNet18 | 2 | Cũ, y như Gói 1: không tăng cường, tốc độ học không đổi |
| `r18_2_tc` | ResNet18 | 2 | Mới |
| `r18_24_tc` | ResNet18 | 24 (12 loại quả × tươi/hỏng) | Mới |
| `cnx_24_tc` | ConvNeXt-Tiny | 24 | Mới |

Mỗi hàng chỉ đổi một thứ so với hàng trên. `r18_2_tho` là cầu nối với bài cũ, vì cụm và cách chia đã đổi.

**Cách học mới** gồm hai thứ đi cùng nhau: (a) tăng cường ảnh: cắt lấy 50–100% diện tích, tỉ lệ cạnh 3/4 đến 4/3, xoay tới 30°, lật ngang 50%, đổi độ sáng, tương phản và bão hòa ±20%; (b) lịch học: tăng dần trong epoch đầu rồi giảm theo cosin về 0.

Còn lại giữ như Gói 1: AdamW, 15 epoch, lô 32 ảnh, tốc độ học 10⁻³ cho lớp cuối và 10⁻⁴ cho phần thân, weight decay 10⁻⁴, trọng số lớp theo tần suất, trọng số ImageNet, luôn lấy epoch cuối. Không dò siêu tham số. Mỗi cặp chia một hạt giống, dùng chung cho hai train.

## 5. Số chính

Với mỗi cấu hình và mỗi cặp chia, tính Macro-F1 hai lần trên **cùng các ảnh**:

- **Đã thấy:** ảnh liên quan chấm bằng model đã học ảnh liên quan với nó.
- **Chưa thấy:** ảnh liên quan chấm bằng model kia.

Ở cả hai lần, ảnh đối chứng lấy trung bình hai model, nên phần này giống hệt nhau. Ảnh liên quan có trọng số (khoảng 1,5) để đại diện cho mọi cụm đủ điều kiện của nhóm.

**Mức tăng** = "đã thấy" trừ "chưa thấy", trung bình 10 cặp chia.

Với 24 lớp, F1 lấy trung bình trên **22 lớp**. Hai lớp mướp đắng vẫn được học nhưng không có ảnh chấm, vì cả 25 cụm của nó đều quá 5%.

Ba giả thuyết xét lần lượt, mức 5% hai phía. Giả thuyết trước không đạt thì giả thuyết sau chỉ được mô tả:

- **H1:** mức tăng trung bình của `r18_24_tc` và `cnx_24_tc` khác 0.
- **H2:** mức tăng của `r18_24_tc` khác `r18_2_tc` (24 lớp so với 2 lớp).
- **H3:** mức tăng của `r18_2_tc` khác `r18_2_tho` (cách học mới so với cũ).

**Khoảng 95%:** rút lại 10.000 lần cả cụm và cặp chia; cụm được rút chung cho mọi cặp. Luôn kèm khoảng t hiệu chỉnh Nadeau–Bengio, tính với tỉ lệ test/train thật (khoảng 0,30). Quyết định "đạt" theo cách rút lại. Nếu khoảng t còn chứa 0 thì **phải viết là chưa chắc**.

**Đã thử bằng dự đoán giả lập** trên đúng cách chia này, 48 lần mỗi trường hợp, cho H1:

| Hiệu ứng cài sẵn | Rút lại: khoảng không chứa 0 | Khoảng t: không chứa 0 |
|---|---|---|
| Không có | 0% | 0% |
| Xóa 15% số lỗi (khoảng 0,4 điểm) | 54% | 19% |
| Xóa 40% số lỗi (khoảng 1,1 điểm) | 100% | 100% |

Vậy nếu hiệu ứng nhỏ thì thí nghiệm này có thể không thấy được.

## 6. Số phụ đã hẹn

- Mức tăng riêng trên ảnh liên quan; phần trăm lỗi mất đi trên ảnh liên quan.
- Mức tăng của từng chiều (T, X); hiệu giữa train 1 và train 2 trên ảnh đối chứng, đáng lẽ quanh 0.
- Từ mạng 24 lớp, gộp về tươi/hỏng rồi tính Macro-F1 2 lớp.
- `cnx_24_tc` trừ `r18_24_tc`.
- Độ vững: bỏ ảnh còn cặp mã băm nghi ngờ với train; chỉ giữ ảnh liên quan nối theo tên tệp.
- Điểm thường báo cáo (mọi ảnh test) so với điểm "chưa thấy", và điểm sau khi xóa ảnh có liên quan khỏi test. Chỉ mô tả.

Mọi phép tính khác là thăm dò và phải ghi rõ.

## 7. Quy tắc khi chạy

- Chạy đủ 80 lượt. Hết giờ thì chạy tiếp ở phiên sau, không dừng sớm vì thấy kết quả.
- Không bỏ lượt nào vì điểm lạ. Chỉ chạy lại khi máy báo lỗi.
- Nếu không thể chạy đủ, dùng các cặp chia đã xong trọn vẹn và ghi rõ còn mấy cặp.

## 8. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Báo đủ bốn cấu hình và ba giả thuyết. Số chính của bài vẫn là 0,64 theo kế hoạch cũ; gói này là thí nghiệm thêm, có kế hoạch riêng, lập sau khi đã biết kết quả cũ |
| H1 đạt | Ảnh trùng cũng làm điểm cao lên ở bài toán 24 lớp, với mạng học toàn bộ |
| H1 không đạt | Chưa thấy ảnh hưởng ở bài toán 24 lớp; báo khoảng tin cậy; không nói "không có tác hại". Nêu trong tóm tắt |
| H2 đạt, 24 lớp lớn hơn | Bài toán khó hơn thì điểm bị thổi phồng nhiều hơn. Nhắc rằng Macro-F1 của 2 lớp và 24 lớp là hai thước đo khác nhau |
| H2 đạt, 24 lớp nhỏ hơn | Nói đúng như vậy, và bỏ câu phỏng đoán ngược lại ở mục 3.7 |
| H2 không đạt | Chưa thấy khác nhau rõ; bỏ hoặc sửa câu phỏng đoán ở mục 3.7 |
| H3 đạt | Nói cách học mới làm mức tăng lớn hơn hay nhỏ hơn; không tách được phần nào do tăng cường, phần nào do lịch học |
| H3 không đạt | Chưa thấy cách học làm thay đổi mức tăng |
| `r18_2_tho` khác 0,75 của Gói 1 | Nói rõ cụm, cách chia và cách chấm đã đổi, nên hai số không so trực tiếp được |
| Đối chứng lệch rõ khỏi 0 | Nêu ra |
