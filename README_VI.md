# Ảnh trùng và gần trùng trong phân loại rau quả tươi – hỏng

*English: see [README.md](README.md).*

Mã, danh sách dữ liệu, cách chia, dự đoán và kết quả của bài:

> **Duplicate and near-duplicate images in fresh–rotten produce classification: what they add to test scores and why deleting them does not show it**
> Nguyen Ngoc Anh, Tran Van Triet, Huynh Phuong Linh, Huynh Huu Hung

Nhiều bộ ảnh rau quả công khai dùng lại ảnh của nhau. Vì vậy bản sao của một ảnh test thường lọt vào tập train, và điểm test cao lên nhờ mô hình đã thấy ảnh đó. Kho này giúp làm ba việc:

1. Tìm ảnh trùng và gần trùng trong ba bộ dữ liệu Kaggle.
2. Đo xem chúng nâng điểm lên bao nhiêu, trên cùng một tập ảnh test.
3. Kiểm tra cách làm tắt "xóa ảnh trùng khỏi test". Cách này không đo được điều đó.

**Kho không chứa ảnh chụp nào.** Mỗi ảnh được nhận ra bằng mã băm SHA-256 và đường dẫn trong bộ dữ liệu Kaggle.

## Kết quả chính

![Tỉ lệ ảnh test có ảnh họ hàng trong train](4_hinh/overlap.png)

*Chia ngẫu nhiên 80:20 sau khi đã bỏ tệp giống hệt: vẫn còn nhiều ảnh test có họ hàng trong train.*

- Bộ B chứa trọn 13.599 ảnh của bộ A.
- Trong thư mục test có sẵn của A và B, ảnh nào cũng có bản sao hoặc phiên bản khác trong train.

![Mức tăng điểm do ảnh họ hàng](4_hinh/gains.png)

| Phép đo | Mức tăng Macro-F1 (điểm) | Khoảng 95% |
|---|---|---|
| Thí nghiệm mã băm (chạy đầu tiên), 2 lớp (**số chính theo các kế hoạch**) | 0,64 | 0,39 đến 0,89 |
| Thí nghiệm chính (chạy sau), 24 lớp (**số đo chính của bài**, chọn vì thiết kế tốt hơn, sau khi đã biết cả hai kết quả, trái với kế hoạch) | 1,72 | 1,35 đến 2,18 |
| ResNet18, 24 lớp, 45 epoch, có tập kiểm định | 2,53 | 2,03 đến 3,09 |
| Vision transformer (DeiT-S/16) học toàn mạng, 24 lớp, 5 trên 10 cách chia | 1,51 | 1,07 đến 2,02 |
| Thư mục có sẵn của bộ A (một cách chia) | 1,19 | 0,75 đến 1,70 |
| Thư mục có sẵn của bộ B (một cách chia) | 5,63 | 4,81 đến 6,55 |

**Đừng so thẳng các dòng với nhau**, vì số lớp, loại ảnh và tỉ lệ ảnh bị dính khác nhau.

Vision transformer được thêm sau cùng và không tính vào 1,72. Chỉ chạy năm cách chia vì hết giờ GPU; notebook dừng theo đồng hồ, không theo điểm. Trên đúng năm cách chia đó, ResNet18 tăng 1,87, ConvNeXt-Tiny 1,20 và MobileNetV2 2,00 điểm. Chưa thấy DeiT-S/16 khác rõ với mạng nào trong ba mạng này.

Con số 1,72 thay đổi ra sao khi đổi từng thứ một (phân tích thăm dò):

| Cách tính | Mức tăng (điểm) | Khoảng 95% |
|---|---|---|
| Bỏ các ảnh có nhãn sai | 1,57 | 1,22 đến 1,98 |
| Sửa nhãn sai lúc chấm, không học lại | 1,42 | 1,04 đến 1,87 |
| Bỏ mọi lượt mà cả bốn mạng đều đoán sai | 1,20 | 0,95 đến 1,48 |
| Bỏ ảnh đậu bắp | 1,15 | 0,88 đến 1,45 |
| Chỉ giữ liên kết theo tên hoặc điểm từ 0,92 | 1,89 | 1,41 đến 2,50 |

Hai người đã xem 123 ảnh mà không thấy nhãn: 83 ảnh cả bốn mạng đều đoán sai và 40 ảnh đối chứng. Trong 83 ảnh có 19 ảnh sai nhãn, 46 ảnh đúng, 18 ảnh chưa rõ. Đây **không phải** tỉ lệ nhãn sai của cả bộ dữ liệu. Còn 588 ảnh mà một đến ba mạng đoán sai thì chưa ai xem. Nếu chúng sai nhãn với tỉ lệ như 83 ảnh trên thì mức tăng chỉ còn khoảng 0,9 điểm, và khoảng 0,4 nếu tính cả ảnh chưa rõ là sai. Hai số này là ước tính, không phải số đo.

![So cách xóa ảnh với mức tăng thật](4_hinh/deletion.png)

- **Chia ngẫu nhiên, xóa hết ảnh có họ hàng:** độ chính xác giảm bằng 2,3 đến 2,9 lần mức tăng, ở cả bốn mạng và mọi cách chia, vì ảnh còn lại khó hơn. Chỉ tính bản sao chứng minh được bằng tên tệp (sáu lớp của bộ A) thì là 2,9 đến 3,8 lần. Bỏ những ảnh đối chứng mà SSCD thấy có ảnh giống trong train thì là 2,8 đến 3,5 lần.
- **Thư mục có sẵn của bộ B, chỉ xóa tệp giống hệt:** độ chính xác không giảm, dù ảnh họ hàng đã nâng nó lên 4,79 điểm. Ảnh còn lại vẫn có phiên bản khác trong train, và dễ hơn ảnh bị xóa.
- **Một nghiên cứu khác về ảnh da** ([doi:10.3390/app162311866](https://doi.org/10.3390/app162311866)): tính từ số họ công bố thì xóa ảnh làm điểm giảm 2,6, còn mức tăng là 11,6.

Ảnh họ hàng xóa mất 85 đến 95% số lỗi của bốn mạng trên những ảnh bị ảnh hưởng.

## Cách đo

![Thiết kế thí nghiệm chính](4_hinh/design.png)

Các ảnh có họ hàng với nhau được gom thành *cụm*. Cụm có ảnh test được chia ngẫu nhiên thành hai nửa T và X. Tập train 1 giữ họ hàng của T, tập train 2 giữ họ hàng của X. Hai tập bằng nhau về số ảnh và số cụm. Mỗi ảnh test được chấm hai lần: một lần bởi mô hình đã thấy họ hàng của nó, một lần bởi mô hình chưa thấy.

## Trong kho có gì

| Thư mục, tệp | Nội dung |
|---|---|
| `1_du_lieu/` | Kế hoạch viết trước mỗi bước, cách chia, cụm ảnh, danh sách ảnh đem chấm |
| `2_kaggle/*.ipynb` | Chín notebook chạy trên Kaggle: 3 (mã băm, cụm, cách chia), 4 (hai thí nghiệm đầu), 6 (máy dò thứ hai), 7 (thí nghiệm 24 lớp), 8 (kiểm bằng SSCD), 9 và 10 (các lượt chạy thêm), 11 (dựng trang xem nhãn; kết quả của nó có ảnh nên hãy để riêng tư), 12 (một vision transformer; kế hoạch `1_du_lieu/KE_HOACH_GOI_V.md` được đăng trước khi biết kết quả) |
| `2_kaggle/ma_nguon/` | Mã nguồn của notebook và mã phân tích |
| `3_ket_qua/notebook_1/` | Mã băm của cả 69.555 tệp |
| `3_ket_qua/notebook_3/anh.csv` | **Bảng chính:** mỗi dòng là một trong 33.981 ảnh khác nhau |
| `3_ket_qua/notebook_4/`, `goi_cd/`, `goi_G/`, `goi_H/`, `goi_V/` | Dự đoán, cấu hình và kết quả của từng lượt chạy |
| `3_ket_qua/goi_E/`, `goi_F/` | Điểm giống nhau theo máy dò thứ hai và theo SSCD |
| `3_ket_qua/xem_nhan/` | Câu trả lời của hai người xem nhãn (đã ẩn tên) và kết quả |
| `3_ket_qua/so_lieu_*.json` | Các số khác dùng trong bài |
| `4_hinh/` | Bốn biểu đồ ở trên và mã vẽ. Không có ảnh chụp |
| `kiem_goi.py`, `SHA256SUMS.txt` | Kiểm tệp có nguyên vẹn không, và so số tính lại với số đã lưu |

Bảng mô tả từng tệp mã, từng cột và từng từ viết tắt có trong [README.md](README.md).

## Tính lại các số (không cần GPU, không cần ảnh)

```bash
git clone https://github.com/NNA11111111/DG37_Dotuoitraicay.git
cd DG37_Dotuoitraicay
pip install -r requirements.txt
python -B kiem_goi.py truoc          # kiểm tệp, giữ một bản kết quả cũ
cd 2_kaggle/ma_nguon
python -B phan_tich_goi_cd.py        # thí nghiệm chính
python -B phan_tich_goi_F.py         # kiểm bằng SSCD
python -B phan_tich_goi_G.py         # chạy thêm, nhóm đầu (vài phút)
python -B phan_tich_goi_H.py         # thư mục có sẵn và 45 epoch (vài phút)
python -B kiem_gop_y_v12.py          # tỉ lệ ảnh test có họ hàng
python -B kiem_gop_y_v13.py          # xóa ảnh với mô hình học toàn bộ ảnh
python -B kiem_gop_y_v14.py          # so với nhãn của nhóm khác, tách bộ B theo loại bản sao (đọc hai tệp nhỏ trên mạng)
python -B phan_tich_xem_nhan.py      # kết quả xem nhãn
python -B kiem_gop_y_v15.py          # mức tăng khi bỏ nhãn sai, bỏ từng loại quả, ngưỡng 0,92
python -B phan_tich_goi_V.py         # vision transformer (khoảng một phút)
python -B kiem_gop_y_v16.py          # từng loại quả, vì sao xóa ảnh làm điểm giảm nhiều, nguồn ảnh, 45 so với 15 epoch
python -B kiem_gop_y_v17.py          # xóa ảnh so với mức tăng, trên cùng cặp mô hình (vài phút)
python -B kiem_gop_y_v18.py          # như trên với bản sao chắc chắn, nhãn chưa xem, lớp mướp đắng (vài phút)
cd ../..
python -B kiem_goi.py sau            # so số mới với số đã lưu, phải ra 0.0
```

## Huấn luyện lại

1. Vào Kaggle, tạo notebook rồi nhập tệp `.ipynb`.
2. Thêm ba bộ dữ liệu bên dưới, và kết quả của các notebook trước nếu ô đầu tiên yêu cầu.
3. Bật *GPU T4 x2* và *Internet*, rồi bấm chạy hết.

| Tên trong bài | Bộ dữ liệu Kaggle | Giấy phép ghi trên Kaggle |
|---|---|---|
| A | `sriramr/fruits-fresh-and-rotten-for-classification` | không rõ |
| B | `swoyam2609/fresh-and-stale-classification` | CDLA-Permissive 1.0 |
| C | `muhriddinmuxiddinov/fruits-and-vegetables-dataset` | CC0 |

## Những điều cần nhớ khi dùng

- Quan hệ họ hàng là do máy suy ra, chưa có chuẩn vàng. Trên 161 cặp ảnh của bộ A đã được một nghiên cứu khác gắn nhãn bằng mắt ([doi:10.5281/zenodo.25125422](https://doi.org/10.5281/zenodo.25125422)), 41 trong 42 cặp mà máy dò thứ hai nối đúng là cùng một ảnh, nhưng nó bỏ sót 18 trong 59 cặp như vậy. Tập train "sạch" vẫn còn sót ảnh giống: 27% ở thí nghiệm mã băm và 11% ở thí nghiệm chính, theo SSCD.
- Theo SSCD, 60% ảnh đối chứng của thí nghiệm mã băm cũng có ảnh giống trong train. Bỏ chúng đi thì mức tăng còn 0,56 điểm, và khoảng thận trọng khi đó chứa 0.
- Nhãn lấy từ tên thư mục. Mới có 123 ảnh được hai người xem lại, một trong hai người là tác giả. Có thể còn nhãn sai khác.
- Phần soát 300 cặp ảnh bằng mắt không đạt mức kiểm tra ở cả ba lượt (13, 12 và 12 trên 20 cặp biết trước, cần 18), nên không dùng.
- Chưa có bộ ảnh test độc lập. Chưa chạy lại mô hình của bài báo nào khác. Chưa thử mạng lớn hay mạng học trước trên dữ liệu lớn hơn ImageNet-1K rồi học lại toàn mạng.
- Kế hoạch viết trước từng bước. Chỉ kế hoạch của vision transformer được đăng ở đây trước khi biết kết quả, các kế hoạch khác thì không. Kế hoạch sau được viết khi đã biết kết quả trước.
- Các kế hoạch ghi số chính là 0,64. Bài lấy 1,72 làm số đo chính, tức là làm khác kế hoạch, và quyết định này có sau khi đã biết cả hai kết quả.

## Giấy phép

Mã: MIT. Danh sách, cách chia, dự đoán và kết quả: CC BY 4.0. Ảnh chụp thuộc về chủ của chúng và không nằm trong kho.
