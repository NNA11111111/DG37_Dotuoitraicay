# DG37, Gói 1: kế hoạch phân tích chốt trước khi chạy

Lập ngày 24/12/2026, trước khi huấn luyện lượt nào của Gói 1. Người dùng chọn Gói 1 ngày 24/12/2026.

Sau khi chạy, **không sửa tệp này**. Mọi phân tích ngoài tệp này đều phải ghi trong bài là "thêm sau khi đã thấy kết quả". Notebook 4 ghi mã của tệp này (16 ký tự đầu của SHA-256) vào từng lượt chạy, nên sửa một chữ là lộ.

Điều đã biết trước khi lập kế hoạch: kết quả 24 lượt cũ (trung bình bốn cấu hình +0,66 điểm). Cách chia mới chỉ được chỉnh dựa trên số đếm ảnh và số cụm, không dựa trên điểm số nào.

## 1. Câu hỏi

1. Trên hợp ba bộ công khai chia ngẫu nhiên, học ảnh liên quan tới ảnh test làm Macro-F1 cao lên bao nhiêu?
2. Mức đó có lớn hơn khi mạng được học toàn bộ không?
3. Ở bộ A, ảnh chụp cách nhau vài giây có gây rò rỉ như bản sao không?

## 2. Khác gì 24 lượt cũ

| | 24 lượt cũ | Gói 1 |
|---|---|---|
| Ảnh | 30.499 ảnh có trong đồ án sinh viên | Toàn bộ hợp A + B + C, khoảng 33.981 ảnh |
| Cách chia gốc | Của đồ án | Ngẫu nhiên, theo từng loại quả và nhãn |
| Số lần chia | 1 | 10 |
| Chọn epoch | Theo tập val (val gốc bị rò rỉ) | Luôn dùng epoch cuối (15), không có tập val |
| Mạng học toàn bộ | Không | Có, ResNet18, BatchNorm cập nhật bình thường |

Ảnh trùng từng byte được bỏ **trước** khi chia. Đây là bước làm sạch thường gặp, nên phần rò rỉ còn lại chỉ là ảnh cùng gốc và ảnh gần giống. Cách này làm mức tăng đo được nhỏ hơn hoặc bằng trường hợp không bỏ, tức là phép thử khắt khe hơn.

## 3. Phần 1: hợp A + B + C (100 lượt)

**Chia.** Chia ngẫu nhiên 5 phần, làm 2 lần, được 10 cặp. Mỗi cặp lấy một phần (20% ảnh) làm test, còn lại là train.

**Hai kiểu train trong một cặp.** Từ cùng một train ngẫu nhiên:
- Chọn ngẫu nhiên 1/3 số cụm test có ảnh liên quan ở train (tỉ lệ như nhau ở mọi nhóm). Ghép mỗi cụm đó với một cụm khác cùng nhóm có số ảnh gần bằng.
- Train **rò**: giữ ảnh của các cụm test đã chọn, cắt các cụm ghép.
- Train **sạch**: cắt các cụm test đã chọn, giữ các cụm ghép.

Hai train bằng nhau tuyệt đối về số ảnh và số cụm trong từng nhóm (loại quả, nhãn). Chỉ khác ở chỗ cụm nào bị cắt.

**Ảnh đem chấm.** Mỗi cụm một ảnh, chọn theo mã băm:
- nhóm **liên quan**: các cụm test đã chọn;
- nhóm **đối chứng**: các cụm nằm trọn trong test.

Không chấm cụm chứa nhiều nhãn hoặc nhiều loại quả, và cụm chiếm hơn 5% ảnh train của nhóm.

**Cấu hình.** Bốn cấu hình cũ (DINOv2 và ResNet18, đóng băng và mở khối cuối) và ResNet18 học toàn mạng. Siêu tham số giữ như cũ, không tăng cường ảnh. Mỗi cặp một hạt giống, dùng chung cho hai kiểu train.

### Số chính

**Mức tăng** = Macro-F1 (train rò) trừ Macro-F1 (train sạch), trên cùng ảnh đem chấm, trung bình 10 cặp. Ảnh nhóm liên quan có trọng số (khoảng 3) để đại diện cho mọi cụm test của cách chia ngẫu nhiên.

Ba giả thuyết xét lần lượt, mức 5% hai phía. Giả thuyết trước không đạt thì các giả thuyết sau chỉ được mô tả:

- **H1:** trung bình bốn cấu hình cũ khác 0.
- **H2:** ResNet18 học toàn mạng khác 0.
- **H3:** ResNet18 học toàn mạng khác ResNet18 chỉ mở khối cuối.

### Khoảng tin cậy

Rút lại 10.000 lần, mỗi lần rút lại cả cụm và cả 10 cặp chia. Cụm được rút chung cho mọi cặp. Kèm khoảng t có hiệu chỉnh Nadeau–Bengio để tham khảo; khoảng này rộng hơn nhiều.

Đã thử trước bằng dự đoán giả lập trên đúng cấu trúc này, 96 lần mỗi trường hợp: khoảng chính phủ đúng 98%; khi không có hiệu ứng thì báo nhầm 2%; khi hiệu ứng thật khoảng 0,8 điểm thì phát hiện được 99%. Khoảng t phủ 100%, tức là quá thận trọng.

### Số phụ đã hẹn trước

- Mức tăng riêng ở nhóm liên quan, nhóm đối chứng, và hiệu của hai nhóm.
- Nhóm đối chứng có tương đương 0 không: khoảng 90% của trung bình bốn cấu hình nằm gọn trong ±0,5 điểm.
- Mức tăng không dùng trọng số; riêng ảnh cùng gốc và riêng ảnh gần giống.
- Điểm "báo cáo thường" (chấm mọi ảnh test) và điểm mỗi cụm một ảnh của model học train rò.
- Láng giềng gần nhất theo đặc trưng DINOv2 (chỉ nhớ, không học).
- Thứ hạng năm cấu hình ở hai kiểu train.

## 4. Phần 2: riêng bộ A theo giờ chụp (90 lượt)

Bộ A có 1.511 ảnh chụp, mỗi ảnh 9 bản. Xếp theo giờ, cắt thành khối 5 ảnh chụp liên tiếp, chia các khối vào 10 phần. Mỗi ảnh chụp làm test đúng một lần, chấm một bản chọn theo mã băm.

Ba kiểu train, bằng nhau về số ảnh và số ảnh chụp trong từng nhóm:

| Kiểu | Train có gì |
|---|---|
| Có bản sao | Các bản khác của chính ảnh test, như cách chia sẵn của Kaggle |
| Khác ảnh chụp | Không có bản nào của ảnh test, nhưng còn ảnh chụp sát giờ |
| Cách xa giờ | Cách mọi ảnh test cùng loại quả trên 60 giây và không cùng cụm |

Ba cấu hình: DINOv2 đóng băng, ResNet18 mở khối cuối, ResNet18 học toàn mạng.

Hai số đã hẹn, lấy trung bình ba cấu hình, gộp cả 10 phần: (a) có bản sao trừ khác ảnh chụp; (b) khác ảnh chụp trừ cách xa giờ. Khoảng 95% rút lại phần rồi rút khối trong phần. Đây là kết quả phụ, không nằm trong chuỗi H1–H3.

## 5. Quy tắc khi chạy

- Chạy đủ 190 lượt. Nếu hết giờ GPU thì chạy tiếp ở phiên sau, không dừng sớm vì thấy kết quả.
- Không bỏ lượt nào vì điểm lạ. Chỉ chạy lại khi máy báo lỗi.
- Nếu không thể chạy đủ, dùng các cặp đầu tiên đã xong trọn vẹn và ghi rõ còn mấy cặp.
- Trước khi huấn luyện được phép sửa cách chia nếu phép kiểm tự động không đạt. Khi đó ghi lại lý do ở mục 7.

## 6. Kết quả ra sao thì viết vậy

| Kết quả | Viết trong bài |
|---|---|
| H1 đạt | Mức tăng được xác nhận trên dữ liệu công khai, chia ngẫu nhiên, nhiều lần chia |
| H1 không đạt | Không xác nhận được mức +0,66 của lần đầu; báo khoảng tin cậy, không nói "không có tác hại" |
| H2, H3 đạt | Mạng học toàn bộ chịu ảnh hưởng, và nhiều hơn mạng chỉ mở khối cuối (hoặc ít hơn, tùy dấu) |
| Phần 2 (b) lớn hơn 0 | Tách theo ảnh chụp chưa đủ sạch với bộ A, phải tách theo giờ |
| Phần 2 (b) quanh 0 | Báo khoảng tin cậy; chỉ nói chưa thấy khác |
| Nhóm đối chứng lệch rõ khỏi 0 | Nêu ra; hai train khác nhau ở điều ngoài rò rỉ |

## 7. Thay đổi trước khi huấn luyện

- So với đề xuất trong `4_ban_thao/KE_HOACH_SUA_v2.md`: tăng từ 5 lên 10 cặp chia ở cả hai phần (95 lên 190 lượt) để khoảng tin cậy hẹp hơn. Thời gian tăng ít vì bỏ ảnh trùng từng byte trước khi chia nên mỗi lượt ngắn hơn.
- Dùng thẳng tên tệp trong ba bộ công khai để gom cụm, không dùng danh sách tên của đồ án.
