# DG37: xem lại nhãn của những ảnh luôn bị đoán sai

Lập ngày 29/12/2026, theo góp ý của mentor cùng ngày. Lúc lập **đã biết** mọi kết quả huấn luyện, **chưa ai** xem ảnh. Từ lúc có người bắt đầu xem thì không sửa tệp này và `xem_nhan_danh_sach.csv`.

## Câu hỏi

Ở thí nghiệm 2, có 83 ảnh (94 lượt chấm) mà cả bốn mô hình 24 lớp đều đoán sai khi tập học không có ảnh họ hàng. Bỏ chúng đi thì mức tăng còn 1,20 thay vì 1,72 điểm. Bao nhiêu ảnh trong đó có nhãn gốc sai?

## Cách xem

- 123 ảnh: 83 ảnh trên, trộn với 40 ảnh đối chứng cùng cơ cấu nhãn, rút ngẫu nhiên trong những ảnh cả bốn mô hình đều đoán đúng. Trang xem không cho biết ảnh nào thuộc nhóm nào, không có nhãn gốc, tên tệp hay dự đoán.
- Hai người xem riêng, thứ tự ảnh khác nhau. Mỗi ảnh trả lời hai câu: loại quả, và tươi hay hỏng. Cả hai câu đều có ô "không chắc". Mỗi ảnh hiện ít nhất 3 giây mới chọn được.
- Người đã đọc phụ lục của tệp nhận xét ngày 29/12/2026 hoặc `xem_nhan_khoa.csv` thì đã thấy nhãn, phải ghi lại điều đó.

## Cách đọc, chốt trước khi xem

1. **Người xem đạt** nếu chọn đúng tươi/hỏng ở ít nhất 34 trên 40 ảnh đối chứng. Người không đạt vẫn được báo, nhưng câu trả lời không dùng để kết luận.
2. **Nhãn gốc sai:** cả hai người cùng chọn một câu trả lời rõ ràng, khác nhãn gốc, ở phần tươi/hỏng hoặc phần loại quả. Đếm riêng từng phần.
3. **Nhãn gốc đúng:** cả hai người đều chọn đúng nhãn gốc ở cả hai phần.
4. Còn lại là **chưa rõ**.
5. Báo mức đồng thuận của hai người (tỉ lệ giống nhau và kappa) ở phần tươi/hỏng, cho cả 123 ảnh.
6. Tính lại mức tăng của hai mạng 24 lớp theo hai cách: bỏ các ảnh có nhãn sai; và sửa nhãn của chúng rồi chấm lại. Ghi rõ là phân tích thêm sau.

## Viết trong bài

- Kết quả ra sao cũng báo: số nhãn sai, số chưa rõ, mức đồng thuận, và hai con số ở mục 6.
- Chỉ xem ảnh luôn bị đoán sai và 40 ảnh đối chứng, nên không suy ra tỉ lệ nhãn sai của cả bộ dữ liệu.
- Nếu chỉ một người đạt thì ghi là một người, và gọi là "nhãn nghi sai".
