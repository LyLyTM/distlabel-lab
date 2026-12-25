# distlabel-lab

Phòng thí nghiệm exact cho **gán nhãn khoảng cách với decoder cố định**:
một decoder duy nhất `D` trên các cặp nhãn (ký hiệu) của bảng chữ cỡ
`M` phải trả lời đúng khoảng cách trong **mọi** đồ thị của một họ —
mỗi đồ thị `G` gán cho đỉnh `v` một nhãn `f_G(v)` sao cho
`D(f_G(u), f_G(v)) = dist_G(u, v)` với mọi cặp `u, v`, kể cả `u = v`.
Độ dài nhãn là `ceil(log2 M)` bit.

Nguồn cảm hứng: Stephen Alstrup, Mads Vestergaard Jensen,
*Near-Optimal Distance Labeling for Unweighted Planar Graphs*,
arXiv:2612.41099 (nộp 24/12/2026). Lab chỉ đọc **abstract**: mọi đồ thị
phẳng không trọng số `n` đỉnh có nhãn khoảng cách exact
`O~(n^{1/3})` bit/đỉnh với decoder cố định, khớp cận dưới
`Omega(n^{1/3})` sai khác polylog; thành phần chính là định lý gán
nhãn cho từ nhị phân, cho phép cực tiểu hoá tổng hai dãy khoảng cách
dọc đường phân cách dài `d` bằng `O~(sqrt d)` bit. Lab **không** tái
lập chứng minh hay scheme của tác giả; thay vào đó lab tính **exact**
bảng chữ tối thiểu `M` cho các họ nhỏ bằng backtracking có phá đối
xứng và lookahead nhúng được, và kiểm tra exact thành phần min-plus
trên đường phân cách.

Toàn bộ tính toán là số nguyên exact, chỉ thư viện chuẩn Python.

## Vì sao decoder cố định là toàn bộ bài toán

Với một đồ thị duy nhất, hoặc nếu decoder được phép phụ thuộc đồ thị,
`M = n` luôn đủ: mỗi đỉnh một ký hiệu riêng, mã hoá cứng ma trận
khoảng cách vào `D`. Điều kiện `u = v` ép `D(s, s) = 0`, nên trong
một đồ thị hai đỉnh khác nhau không bao giờ chung nhãn và `M >= n`.
Cái khó duy nhất là **một** `D` phải phục vụ cả họ: ma trận khoảng
cách của mỗi đồ thị phải là ma trận con cảm sinh của cùng một ma trận
decoder đã tô màu. Lab kiểm chứng điều này bằng ablation ở mục dưới:
bỏ điều kiện `u = v` (decoder chỉ hứa trả lời cặp đỉnh phân biệt,
`D(s, s)` tự do) thì bảng chữ sụp xuống rõ rệt.

## Phát hiện chính

- **Cây: M = 2, 3, 5, 7, 10 tại n = 2..6 (exact), n = 7 có
  11 <= M <= 14.** Cận dưới n=7 là chứng minh máy (M <= 10 vô nghiệm),
  cận trên là nhãn annealing tìm được (0 conflict). Số bit tương ứng
  1, 2, 3, 3, 4 — tại n nhỏ, `ceil(log2 n)` bit cho danh tính đã
  chiếm phần lớn; phần vượt `M/n` = 1, 1, 1.25, 1.4, 1.67 mới là giá
  của decoder cố định. Đồ thị liên thông mọi loại: M = 2, 4, 7 tại
  n = 2, 3, 4 (exact); n = 5 có `9 <= M <= 14` (cận dưới exact từ họ
  con 6 đồ thị {P5, S5, C5, K5, W5, K2,3} có M = 9, cận trên
  annealing trên cả 21 đồ thị).
- **Họ trải nhiều n ép bảng chữ lớn hơn hẳn từng n riêng lẻ.**
  Đường đi 2..10 một mình M = 10 và sao 2..10 một mình M = 10 (đúng
  cận tầm thường `M = n_max`), nhưng đường đi + sao 2..8 hợp lại
  M = 13. Chu trình 3..8 M = 11, chu trình 3..12 chứng minh được
  M >= 17 (M = 12..16 vô nghiệm; M = 17 chưa quyết được trong giới
  hạn nút). Bánh xe 4..8 M = 10. Tương tác giữa các đồ thị, không
  phải từng đồ thị, là thứ chịu lực.
- **Hỗn hợp phẳng n = 6: 10 <= M <= 12.** Họ {P6, S6, C6, W6, lưới
  2x3, fan, lưới tam giác hoá 2x3}: họ con {P6, S6, W6, lưới 2x3} đã
  có M = 10 exact, annealing tìm được nhãn M = 12 cho cả họ. Năm
  triangulation phẳng ngẫu nhiên n = 8 (xếp chồng mặt) có nhãn
  M = 12 theo annealing.
- **Ablation bỏ `u = v`: bảng chữ sụp.** Decoder chỉ hứa cặp phân
  biệt: cây n = 3..6 có M = 2, 4, 5, 7 (so với 3, 5, 7, 10 chuẩn),
  đồ thị liên thông n = 3, 4 có M = 2, 4 (so với 4, 7). Sao K1,5 một
  mình sụp từ M = 6 xuống M = 2 (tâm một nhãn, mọi lá một nhãn,
  `D(lá, lá) = 2`). Điều kiện đường chéo `D(s, s) = 0` chịu lực
  thật, không phải quy ước.
- **Thành phần min-plus trừu tượng: nén bằng 0.** Dãy khoảng cách
  dọc đường phân cách dài `d` là dãy 1-Lipschitz; chuẩn hoá min = 0
  có đúng `3^{d-1}` dãy, và mọi dãy có **profile min-plus phân
  biệt** (kiểm chứng exact tới d = 6, 243 dãy): hai dãy chung nhãn
  sẽ ép decoder trả lời giống nhau trước mọi dãy thứ ba, nên
  M = 3^{d-1}, tức `(d-1) log2 3` bit — không nén được chút nào.
  Dãy bước +-1 (từ nhị phân, trường hợp đồ thị hai phía) cũng vậy:
  M = 2^{d-1}, `d-1` bit, profile phân biệt tới d = 7. Vậy scheme
  `O~(sqrt d)` bit của bài báo không thể chỉ dựa trên họ dãy trừu
  tượng: nó phải dùng cấu trúc thực hiện chung trong đồ thị phẳng
  (cặp dãy nào thật sự xuất hiện ở hai phía đường phân cách), điều
  lab không tái lập được từ abstract.
- **Dãy thực hiện trên lưới thì rất ít.** Lưới R x R, đường phân
  cách là cột giữa: min-plus cho khoảng cách **exact** mọi cặp
  trái–phải (0 lỗi tại R = 5, 7, 9, 11), nhưng **mọi** cặp cùng phía
  đều bị ước lượng quá (45/45, 210/210, 630/630, 1485/1485) — đúng
  như lý thuyết separator hứa. Số dạng dãy chuẩn hoá thật sự xuất
  hiện chỉ là R, so với `3^{R-1}` dãy Lipschitz trừu tượng: tính
  thực hiện được thu hẹp họ dãy theo cấp số mũ.
- **Cận đếm màu cặp yếu.** Đếm số cặp ký hiệu theo từng giá trị
  khoảng cách (`C(M,2) >= sum_v P_v`) cho M >= 8 cho cây n = 6
  (exact 10), M >= 5 cho đồ thị liên thông n = 4 (exact 7),
  M >= 8 cho chu trình 3..8 (exact 11). Cận dưới thật đến từ tương
  tác cấu trúc, không từ đếm cặp.

## Bắt và sửa trong lúc làm

- Solver bản đầu không ép `D(s, s) = 0`, cho phép hai đỉnh trong
  cùng đồ thị chung nhãn — số M khi đó là cận dưới giả. Thêm đường
  chéo 0 mới có các số trên; test ghim sao K1,5 (M = 6 chuẩn, M = 2
  biến thể) để không tái phát.
- Phá đối xứng theo chữ ký hàng decoder từng gộp một ký hiệu đã dùng
  (hàng còn trống) với ký hiệu mới trong biến thể distinct-decoder,
  làm mọi M báo vô nghiệm. Trong mô hình chuẩn, đường chéo 0 khiến
  chữ ký mọi ký hiệu tự khác nhau nên kết quả chuẩn không bị ảnh
  hưởng; bản sửa chỉ gộp ký hiệu chưa dùng, và test hồi quy xác nhận
  lại M cây n = 5 / liên thông n = 4.
- Ứng viên nhãn có hai đỉnh kề chung ký hiệu nhưng đòi hai giá trị
  decoder khác nhau từng lọt qua kiểm tra từng cặp; thêm kiểm nhất
  quán nội bộ và `verify_labeling` đối chiếu mọi nghiệm solver trả về.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 10 bảng, ~90 giây
```

Benchmark gồm: cây exact n = 2..6; đồ thị liên thông exact n <= 4 và
cận n = 5; biến thể distinct-decoder; họ có tên trải nhiều n; hỗn hợp
phẳng n = 6; dãy Lipschitz và dãy +-1 (profile phân biệt); separator
lưới; cận trên annealing; cận đếm màu cặp. Các khẳng định "exact"
đều kèm kiểm chứng nghiệm; chỗ chưa quyết được (cây n = 7 M = 11,
liên thông n = 5, chu trình 3..12 M = 17) ghi rõ là khe cận dưới/cận
trên, không khẳng định tối ưu.

## English summary

Exact small-scale experiments for distance labeling with a **fixed
decoder**: one decoder `D` on label pairs from an alphabet of size
`M` must return the graph distance in every graph of a family
(including `u = v`, forcing `D(s, s) = 0` and injective labels).
Inspired by Alstrup–Jensen, arXiv:2612.41099 (abstract only; their
scheme and proof are not reproduced). Minimum alphabet sizes are
computed exactly by backtracking with symmetry breaking and
embeddability lookahead: trees need M = 2, 3, 5, 7, 10 for n = 2..6
(11 <= M <= 14 for n = 7); connected graphs M = 2, 4, 7 for n = 2..4
(9 <= M <= 14 for n = 5); paths alone and stars alone across n need
only M = n_max, but paths+stars together need M = 13; cycles 3..12
provably need M >= 17. Dropping the `u = v` requirement collapses M
(trees 2, 4, 5, 7), so the diagonal condition is load-bearing. The
abstract min-plus ingredient admits zero compression: all
`3^{d-1}` normalised 1-Lipschitz sequences (and all `2^{d-1}` +-1
sequences) have distinct min-plus profiles, so M equals the number
of sequences; on a grid separator, min-plus is exact across the
separator, always overestimates on the same side, and only R
normalised shapes are realised out of `3^{R-1}` abstract ones.
Standard library only; 22 unit tests; benchmark prints 10 tables.

## Giấy phép

MIT — xem `LICENSE`.
