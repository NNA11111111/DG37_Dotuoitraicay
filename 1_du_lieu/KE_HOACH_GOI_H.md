# Kế hoạch gói H: cách chia gốc của bộ A và B, và học lâu hơn

Viết ngày 27/12/2026, **trước khi chạy notebook 10**, khi đã biết mọi kết quả của các gói trước. Gói này trả lời hai ý nặng nhất trong hai bản góp ý cho bản thảo v12 (`4_ban_thao/gop_y/KIEM_GOP_Y_v12.md`).

Dữ liệu: gói `bd1ea6036a60c50c` (33.981 ảnh). Cách chia: `1_du_lieu/goi_h/`, mã `4b48f702af31b6b5`, tạo bằng `dg37_goi_H_chia.py`. Cụm và quan hệ "ảnh họ hàng" lấy y như Thí nghiệm 3.

## 1. Câu hỏi

- **H1.** Hai bộ A và B có sẵn thư mục train và test, và mọi ảnh test đều có ảnh họ hàng trong train. Người dùng thẳng cách chia đó thì ảnh họ hàng nâng điểm thêm bao nhiêu? Xóa ảnh trùng từng byte khỏi test, như bài [21] đã làm, có cho thấy điều đó không?
- **H2.** Học lâu gấp ba và chọn epoch bằng tập kiểm định thì mức tăng của Thí nghiệm 3 còn không?

## 2. Các lượt huấn luyện: 80 lượt

| Phần | Tập train | Mạng | Số lượt |
|---|---|---|---|
| H1, chia đôi | 2 bộ × 5 lần chia đôi × 2 tập | ResNet18, MobileNetV2 | 40 |
| H1, nguyên bản | 2 bộ × 5 hạt giống, mọi **tệp** của thư mục train, giữ cả tệp lặp | ResNet18, MobileNetV2 | 20 |
| H2 | 10 cách chia của Thí nghiệm 3 × 2 tập, bớt phần kiểm định | ResNet18, 24 lớp | 20 |

- **Chia đôi:** bỏ hết ảnh họ hàng của test thì bộ A chỉ còn 1.206 trên 10.901 ảnh train, nên không làm được "train sạch cùng cỡ với train nguyên bản". Thay vào đó, trong mỗi nhóm (loại quả, nhãn), các cụm có ảnh test được ghép đôi theo cỡ rồi tách ngẫu nhiên thành hai nửa. Tập 1 giữ ảnh train của nửa này, tập 2 giữ của nửa kia. Hai tập bằng nhau về số ảnh và số cụm trong từng nhóm (A khoảng 6.290 ảnh, B khoảng 13.900). Mỗi ảnh chấm được chấm hai lần: có và không có ảnh họ hàng trong train.
- **Ảnh chấm của H1:** mỗi cụm một ảnh của thư mục test. Bộ A 1.084 ảnh, tất cả chắc chắn theo tên tệp. Bộ B 2.286 ảnh: khoảng 1.450 ảnh trùng từng byte với một ảnh train, khoảng 825 ảnh chắc theo tên tệp, dưới 12 ảnh dựa vào máy dò. Không có ảnh đối chứng, vì mọi ảnh test đều có họ hàng.
- **Số lớp của H1:** loại quả × tươi/hỏng. Bộ A 6 lớp. Bộ B học 18 lớp, chấm 14 lớp vì thư mục test không có ớt chuông và khổ qua.
- **Tập kiểm định của H2:** khoảng 10% ảnh train mỗi nhóm, lấy nguyên cụm, chỉ lấy cụm nằm trọn trong phần chung của hai tập train và không có ảnh test. Bỏ khỏi cả hai tập train.
- **Cách học:** y như cách học mới của Thí nghiệm 3 (lô 32, AdamW, 10⁻³ và 10⁻⁴, tăng cường ảnh, epoch đầu tăng dần rồi giảm theo cosin, trọng số ImageNet-1K bản V1). H1 học 15 epoch, lấy epoch cuối. H2 học **45 epoch**, cosin kéo dài đủ 45 epoch. Không dò siêu tham số.
- **Hạt giống:** H1 là 5000 + số lần, H2 là 3000 + số cách chia (như Thí nghiệm 3).
- H2 ghi Macro-F1 trên tập kiểm định (mỗi cụm nặng như nhau) và dự đoán trên ảnh chấm sau **mỗi** epoch.
- Hết giờ thì chạy tiếp lần sau. Phần nào chưa đủ lượt thì chưa phân tích.

## 3. Cách tính

### H1

- **Mức tăng Δ:** Macro-F1 khi có ảnh họ hàng trừ khi không có, cùng ảnh chấm, có trọng số để mỗi nhóm đại diện cho mọi cụm test đủ điều kiện của nó.
- **Số chính của phần này:** Δ của **bộ B**, trung bình hai mạng. Bộ A là số phụ, vì A nằm trong B và Thí nghiệm 2 đã gợi ý kết quả.
- Kèm theo: phần trăm lỗi mất đi; độ chính xác; điểm sau khi gộp về tươi/hỏng; Δ riêng cho ảnh trùng từng byte và ảnh chỉ cùng tên.
- **Điểm thông thường:** mô hình học trên train nguyên bản, chấm mọi tệp test. Tổng độ lệch là điểm này trừ điểm khi không có ảnh họ hàng. Tập train nguyên bản lớn hơn, nên tổng độ lệch **không** phải tác hại của ảnh trùng.
- **Xóa ảnh trùng khỏi test (bộ B):** độ chính xác của mô hình thông thường trên mọi tệp test, trừ độ chính xác của chính nó sau khi bỏ các ảnh test trùng từng byte với ảnh train. So với Δ cũng tính bằng độ chính xác. Dùng độ chính xác vì xóa xong chỉ còn 2.698 ảnh của táo, chuối và cam, đúng bằng thư mục test của bộ A, nên Macro-F1 trước và sau khi xóa không so được. Cả 2.698 ảnh đó vẫn còn ảnh họ hàng trong train.
- **Khoảng tin cậy** 95%: rút lại cụm test và năm lần chia đôi, 10.000 lần. Cách chia gốc chỉ có một, nên khoảng này chỉ nói cho đúng cách chia đó. Không dùng khoảng *t* hiệu chỉnh.

### H2

- **Số chính của phần này:** mức tăng Macro-F1 (22 lớp, ảnh chấm và trọng số của Thí nghiệm 3) ở epoch có điểm kiểm định cao nhất, chọn riêng cho từng mô hình; hòa thì lấy epoch sớm hơn. Khoảng 95% và khoảng *t* hiệu chỉnh như Thí nghiệm 3.
- Kèm theo: mức tăng ở epoch 45; phần trăm lỗi mất đi; hiệu với mức tăng 15 epoch đã có (ResNet18 24 lớp, 2,11), tính theo từng cách chia; đường theo epoch.
- Tập train của H2 nhỏ hơn 10% so với Thí nghiệm 3, nên hiệu với 15 epoch gồm cả phần này.

## 4. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Báo đủ mục 3. Số chính theo kế hoạch của bài vẫn là 0,64, số của Thí nghiệm 3 vẫn là 1,72. Ghi rõ gói này làm sau khi đã biết kết quả khác |
| H1, bộ B: khoảng của Δ nằm trên 0 | "Trên cách chia có sẵn của bộ B, ảnh họ hàng nâng điểm thêm ...", nêu trong tóm tắt |
| H1, bộ B: khoảng của Δ chứa 0 | "Chưa thấy mức tăng trên cách chia có sẵn", nêu trong tóm tắt và kết luận |
| H1: xóa ảnh trùng từng byte làm điểm giảm ít hơn Δ, khoảng của hiệu nằm dưới 0 | "Cách xóa này không cho thấy rò rỉ dù rò rỉ có thật" |
| H1: xóa làm điểm giảm nhiều hơn Δ, khoảng của hiệu nằm trên 0 | "Cách xóa này nói quá mức tăng", giống Thí nghiệm 1 |
| H1: khoảng của hiệu chứa 0 | "Trên bộ B, cách xóa cho số gần mức tăng", nói thẳng là khác Thí nghiệm 1 |
| H1, điểm thông thường | Chỉ nói về hai mạng của bài. Không viết bài báo nào bị thổi phồng bao nhiêu |
| H2: khoảng 95% và khoảng *t* đều trên 0 | "Mức tăng vẫn còn khi học lâu gấp ba và chọn epoch bằng tập kiểm định" |
| H2: khoảng 95% trên 0 nhưng khoảng *t* chứa 0 | Như trên, thêm "chưa chắc" |
| H2: khoảng 95% chứa 0 | "Học lâu hơn thì không còn thấy mức tăng", nêu trong tóm tắt và sửa kết luận |
| H2: hiệu với 15 epoch có khoảng *t* không chứa 0 | Nêu mức tăng nhỏ đi hoặc lớn lên bao nhiêu |
| H2: đường theo epoch | Chỉ mô tả |

Mọi phép tính khác là thăm dò và phải ghi rõ.
