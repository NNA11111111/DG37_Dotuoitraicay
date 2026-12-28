# DG37, gói F: kiểm liên kết ảnh trùng bằng SSCD, chốt trước khi chạy

Lập ngày 26/12/2026. Lúc lập **đã biết** mọi kết quả huấn luyện (gồm cả gói C+D) và kết quả gói E. **Chưa** chạy SSCD trên ảnh nào của bài này.

Từ lúc notebook 8 chạy trên Kaggle thì **không sửa tệp này, `dg37_goi_F.py` và `goi_f/`**. Mã của chúng được ghi trong kết quả.

## 1. Câu hỏi

1. SSCD, công cụ dò bản sao chuẩn trong ngành, có đồng ý với các liên kết mà máy dò gói E tạo ra không?
2. Ở Thí nghiệm 3, ảnh "liên quan" có thật sự có ảnh trùng trong tập train "đã thấy", và không có trong tập train "chưa thấy" không?
3. Nếu chỉ tính trên ảnh được SSCD kiểm, mức tăng của Thí nghiệm 3 và Thí nghiệm 1 là bao nhiêu?

## 2. Cách tính

- Mô hình `sscd_disc_mixup` (ResNet50, bản TorchScript do tác giả phát hành), là bản tác giả khuyên dùng. Không huấn luyện lại, không chỉnh gì.
- Ảnh đưa về 320 × 320 như hướng dẫn của tác giả. SSCD không được thiết kế riêng cho góc xoay lớn, nên ảnh hỏi được thử ở 24 hướng: 12 góc cách nhau 30°, có và không lật gương. Phần trống tô đen.
- **Độ giống** của hai ảnh là cosin lớn nhất trong 24 hướng, tính cả hai chiều (ảnh này hỏi ảnh kia và ngược lại).
- So **mọi cặp** trong 33.981 ảnh. Không dùng tên tệp, mã băm, nhãn hay điểm của gói E để chọn cặp.

## 3. Ngưỡng

Ngưỡng chính **T** là số lớn hơn trong hai số:

- **0,75**, ngưỡng do tác giả SSCD công bố (chính xác 90% trên bộ DISC);
- ngưỡng thấp nhất để tối đa **0,1%** cặp *khác loại quả* lọt qua, tính trên nửa 0 của các nhóm tên. Cặp này lấy 10.000 ảnh ngẫu nhiên, mỗi ảnh ghép với ảnh giống nó nhất thuộc loại quả khác.

Kết quả tại đúng 0,75, tại T − 0,1 và T + 0,1 chỉ để mô tả.

## 4. Chấm SSCD, chỉ trên nửa 1

- Bắt được bao nhiêu phần trăm bản xoay và dịch của bộ A so với bản gốc. Yêu cầu 90%, như gói E.
- Bắt được bao nhiêu phần trăm trong 3.000 ảnh bộ B và C tự biến dạng, **đúng các ảnh đã dùng ở gói E**. Yêu cầu 80% ở từng bộ, như gói E.
- Cho lọt bao nhiêu phần trăm cặp khác loại quả, và cặp cùng loại quả nhưng ngược nhãn.

## 5. Các số phải báo

**a. Đối chiếu hai công cụ.** Phần trăm cặp khác nhóm tên, cùng loại quả, được SSCD xác nhận, theo điểm gói E: từ 0,8; 0,5 đến 0,8; 0,3 đến 0,5; dưới 0,3 (hai nhóm sau lấy mẫu ngẫu nhiên). Phần trăm cặp chỉ nối nhờ mã băm được xác nhận.

**b. Tập train có đúng như thiết kế không.** Với ảnh được chấm ở Thí nghiệm 3 và Thí nghiệm 1: phần trăm ảnh liên quan có ảnh SSCD ≥ T, cùng loại quả, trong tập train "đã thấy" và trong tập train "chưa thấy"; tương tự với ảnh đối chứng.

**c. Số chính của gói F:** mức tăng Macro-F1 trung bình hai mạng 24 lớp trên **ảnh đã kiểm**. Ảnh liên quan phải có ảnh SSCD ≥ T trong train "đã thấy" và không có trong train "chưa thấy"; ảnh đối chứng không có ở cả hai train. Giữ trọng số cũ, khoảng 95% và khoảng t hiệu chỉnh tính như gói C+D. Báo số lớp còn ảnh chấm.

**d. Kèm theo:** bốn cấu hình của Thí nghiệm 3; riêng ảnh liên quan; phần trăm lỗi mất đi; mức tăng trên ảnh đã kiểm của Thí nghiệm 1 (trung bình bốn cấu hình và ResNet18 học toàn bộ).

**e.** Phần trăm ảnh test của cách chia ngẫu nhiên có ảnh SSCD ≥ T trong phần còn lại.

Mọi phép tính khác là thăm dò và phải ghi rõ.

## 6. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| Bất kể ra sao | Báo đủ mục 4 và 5. Số chính của bài vẫn là 0,64, số của Thí nghiệm 3 vẫn là 1,72 theo kế hoạch cũ. Số của gói F đứng cạnh, ghi là kiểm sau khi biết kết quả |
| SSCD không đạt yêu cầu ở mục 4 | Nói thẳng SSCD cũng chưa đủ tốt trên loại ảnh này; không gọi nó là chuẩn vàng |
| Cặp từ 0,8 được xác nhận từ 90% | "Một công cụ chuẩn đồng ý với các liên kết này" |
| Được xác nhận 70% đến dưới 90% | "Đồng ý với phần lớn", nêu số |
| Được xác nhận dưới 70% | Nêu trong tóm tắt rằng nhiều liên kết không được SSCD xác nhận, và "ảnh liên quan" có thể gồm nhiều ảnh chỉ gần giống |
| Train "chưa thấy" còn ảnh SSCD ≥ T cho tối đa 5% ảnh liên quan | "Gần như sạch theo cả hai công cụ". Không viết "sạch hoàn toàn" |
| Trên 5% đến 20%; trên 20% | Nêu số ở mục 3.4 và phần hạn chế; trên 20% thì nêu cả trong tóm tắt |
| Mức tăng trên ảnh đã kiểm có khoảng 95% chứa 0 | Nói rõ trong tóm tắt và kết luận |

SSCD có thể coi hai tấm chụp liền nhau, gần y hệt, là bản sao, hoặc bị nền giống nhau đánh lừa. Khi đọc kết quả phải nhắc điều này.

## 7. Ảnh minh họa

Danh sách cặp ảnh được rút **trước khi xem ảnh**, bằng hạt giống cố định, từ kết quả gói E. Chỉ lấy ảnh không có trong bộ A (giấy phép của A không rõ). Sáu nhóm, mỗi nhóm 8 cặp:

1. cùng một ảnh gốc theo tên tệp;
2. gần trùng, mã băm và máy dò cùng nối;
3. máy dò nối được, mã băm bỏ sót;
4. chụp cách nhau tối đa 10 giây, máy dò không coi là một ảnh;
5. mã băm nối nhầm hai loại quả;
6. nghi ngờ, điểm gói E từ 0,5 đến 0,8.

Trong bài dùng **cặp đầu tiên** của mỗi nhóm theo thứ tự đã rút (hoặc hai cặp đầu nếu đủ chỗ). Chỉ được bỏ qua một cặp khi ảnh có người, có chữ nhận ra được danh tính, hoặc lặp lại cặp đã dùng, và phải ghi lại cặp đã bỏ. Không chọn cặp vì trông đẹp hay thuyết phục hơn.

Ảnh chỉ được in vào bài khi mentor đồng ý, kèm nguồn và giấy phép (bộ B: CDLA-Permissive 1.0; bộ C: CC0).
