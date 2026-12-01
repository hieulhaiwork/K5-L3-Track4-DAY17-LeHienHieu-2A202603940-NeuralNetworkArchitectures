# Báo cáo Day 17 · Neural Network Architectures (MNIST)

- **Họ và tên:** Lê Hiền Hiếu · **MSSV:** `2A202603940` · **Môi trường:** CPU (`torch 2.15.0+cpu`), `n_train = 55,000` cho mọi lượt phân loại.
- **Model & cấu hình được chọn:** `micro_dw5` · config `default-aug2-ep8-lr0.01` (**1,896 tham số**, ít hơn CNN gốc **4.8×**).

---

## 1. So sánh MLP (`raw_mlp`) và CNN (`cnn w8-flatten`) · Vai trò của Weight Sharing

| Model & Config | Params | `val_acc` (3 seeds) | `val_shift4` (3 seeds) | `test_acc` (3 seeds) | `p95` (ms) | `train_s` (s) |
|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` (`default`) | 50,890 | `95.26 ± 0.37%` | `27.85 ± 0.88%` | `95.83 ± 0.34%` | 0.063 | 2.6 |
| `cnn` (`w8-flatten`) | 9,098 | `98.12 ± 0.16%` | `60.35 ± 1.54%` | `98.45 ± 0.09%` | 0.736 | 35.8 |

- **Kết quả:** `cnn` chỉ dùng **9,098 tham số** (ít hơn `raw_mlp` **5.6×** so với 50,890), nhưng đạt `val_acc` cao hơn **+2.86 điểm %** (`98.12%` vs `95.26%`), phương sai qua 3 seed thấp hơn hơn một nửa (`0.16%` vs `0.37%`), và khả năng chịu dịch phải 4 px (`val_shift4`) cao hơn **+32.50 điểm %** (`60.35%` vs `27.85%`).
- **Vai trò của dùng chung kernel (weight sharing):** `raw_mlp` học một trọng số riêng cho từng cặp `(pixel, nơ-ron ẩn)`, nên một nét gạch ở góc trên trái không hề giúp nhận diện cùng nét gạch đó ở giữa ảnh. Ngược lại, trong `conv2d` (`F.unfold` + nhân ma trận), **cùng một bộ lọc 3×3** được nhân với mọi vùng lân cận trên toàn ảnh. Nhờ vậy CNN giảm mạnh số tham số (tránh overfitting), học được đặc trưng biên/nét bất biến cục bộ theo vị trí, và đánh đổi bằng chi phí tính toán trên mỗi ảnh cao hơn (`p95`: `0.736 ms` vs `0.063 ms`).

---

## 2. Shuffle Test (`--permute`, seed 0) · Ảnh hưởng của vị trí tương đối giữa các pixel

| Model (seed 0) | `val_acc` (ảnh gốc) | `val_acc` (`--permute`) | Chênh lệch `val_acc` | `test_acc` (gốc → xáo) |
|---|---:|---:|---:|---:|
| `raw_mlp` (`default`) | `94.90%` | `95.28%` | `+0.38%` | `95.51%` → `95.86%` |
| `cnn` (`w8-flatten`) | `98.22%` | `94.50%` | **`-3.72%`** | `98.43%` → `94.92%` |

- **Giải thích:** MLP duỗi ảnh thành vector 784 chiều và kết nối đầy đủ (fully-connected), nên bất biến với mọi hoán vị cố định của thứ tự pixel — việc xáo pixel gần như không ảnh hưởng (`+0.38%` nằm trong dao động khởi tạo/shuffle batch). Ngược lại, thiên kiến quy nạp (inductive bias) của CNN giả định **các pixel cạnh nhau trong lưới 2D có tương quan hình học** tạo nên nét/đường cong. Khi `--permute` phá hủy cấu trúc lân cận 2D, các ô 3×3 chứa 9 pixel rời rạc không liên quan, làm `val_acc` của CNN tụt **3.72 điểm %** (thậm chí thấp hơn `raw_mlp` trên ảnh đã xáo).

---

## 3. So sánh các thay đổi ở Bước 3 (seed 0) & Phân tích đánh đổi

Ngưỡng lọc theo CNN gốc ở seed 0 (`val_acc = 98.22%`, `val_shift4 = 61.52%`): giữ cấu hình có `val_acc >= 97.72%` (giảm tối đa 0.5 điểm %), rồi chọn `val_shift4` cao nhất.

| Model | Config | Loại | Params | `val_acc` (%) | `val_shift4` (%) | Đạt ngưỡng? | `p95` (ms) | `train_s` (s) |
|---|---|---|---:|---:|---:|:---:|---:|---:|
| `cnn` | `w8-flatten` | Baseline | 9,098 | 98.22 | 61.52 | Mốc | 0.718 | 36.5 |
| `cnn` | `w8-flatten-aug2` | Đổi 1 núm | 9,098 | 98.06 | 90.96 | Đạt | 0.765 | 36.6 |
| `cnn` | `w8-flatten-bn` | Đổi 1 núm | 9,146 | 98.16 | 63.94 | Đạt | 0.986 | 39.2 |
| `cnn` | `w8-gap` | Đổi 1 núm | 1,418 | 66.14 | 64.82 | Không | 0.843 | 35.0 |
| `lstm` | `default` | Kiến trúc khác | 24,714 | 96.78 | 46.78 | Không | 0.590 | 12.5 |
| `cnn_attn` | `default` | Kiến trúc khác | 15,306 | 97.76 | 88.40 | Đạt | 1.468 | 53.9 |
| `micro_dw` | `default` | Kiến trúc mới (2 ep) | 1,750 | 95.68 | 94.44 | Không | 2.377 | 42.5 |
| `micro_dw5` | `default` | Kiến trúc mới (2 ep) | 1,896 | 96.46 | 95.60 | Không | 2.385 | 65.9 |
| `micro_dw` | `default-aug2-ep8-lr0.01` | Ghép (DW 3×3+Res+GAP) | 1,750 | 98.34 | 98.08 | Đạt | 2.829 | 193.8 |
| **`micro_dw5`** | **`default-aug2-ep8-lr0.01`** | **Ghép (DW 5×5+SE+GAP)** | **1,896** | **98.66** | **98.26** | **Đạt (#1)** | **2.376** | **261.3** |

- **So sánh kiến trúc & phân tích đánh đổi:**
  - `lstm` (24,714 params) đọc ảnh tuần tự theo 28 hàng nên train nhanh (`12.5s`, `p95 = 0.590 ms`), nhưng thiếu thiên kiến dịch chuyển ngang khiến `val_shift4` chỉ đạt `46.78%` (thấp hơn CNN gốc `-14.74%`).
  - `cnn_attn` (15,306 params) dùng conv stem + 1 block self-attention + trung bình token giúp `val_shift4` vọt lên `88.40%` (`+26.88%` so với CNN gốc dù không có augmentation), nhưng đổi lại tham số tăng `1.7×` và độ trễ `p95` gấp đôi (`1.468 ms` vs `0.718 ms`).
  - `cnn w8-gap` (1,418 params) cho thấy vì sao GAP một mình thất bại (`val_acc = 66.14%`): 2 lớp conv 3×3 có receptive field quá nhỏ để phân biệt hình học toàn cục sau khi bỏ tọa độ không gian, dù tỷ lệ giữ độ chính xác khi dịch rất tốt (`64.82%`).
  - Từ phát hiện đó, hai kiến trúc siêu gọn `< 2,000` tham số `micro_dw` (1,750 params, 5 tầng Depthwise Separable Residual 3×3 + BN + SiLU + GAP) và `micro_dw5` (1,896 params, Depthwise 5×5 mở rộng receptive field phủ trọn 28×28 + Squeeze-and-Excitation + GAP) được thiết kế và đo riêng ở 2 epoch trước khi kết hợp `--augment 2 --epochs 8 --lr 0.01`. Đánh đổi rõ ràng: chúng cần nhiều epoch hơn và có độ trễ CPU cao hơn (`2.38 ms` vs `0.72 ms` do nhiều lớp nhỏ/BN), nhưng giảm số tham số gần **5×** trong khi vượt mọi mô hình khác về cả độ chính xác lẫn kháng dịch chuyển.

---

## 4. Cấu hình được chọn, kết quả 3 seed & Rủi ro triển khai thực tế

- **Lựa chọn:** **`micro_dw5`** với cấu hình **`default-aug2-ep8-lr0.01`** (`1,896` tham số).
- **Lý do chọn (dựa hoàn toàn trên tập val ở seed 0):** Đạt `val_acc = 98.66%` (vượt ngưỡng `97.72%` và vượt cả CNN gốc `+0.44%`), đồng thời đạt `val_shift4` cao nhất toàn bảng là **`98.26%`** (hơn CNN gốc `+36.74%` và hơn `cnn w8-flatten-aug2` `+7.30%`).

| Model & Config (3 seeds: 0, 1, 2) | Params | `val_acc` (%) | `val_shift4` (%) | `test_acc` (%) | `shift2_acc` (%) | `shift4_acc` (%) | `p95` (ms) | `train_s` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn` (`w8-flatten`, gốc) | 9,098 | `98.12 ± 0.16` | `60.35 ± 1.54` | `98.45 ± 0.09` | `95.26 ± 0.72` | `62.95 ± 1.17` | 0.736 | 35.8 |
| **`micro_dw5` (`default-aug2-ep8-lr0.01`)** | **1,896** | **`98.55 ± 0.13`** | **`98.27 ± 0.01`** | **`98.77 ± 0.10`** | **`98.74 ± 0.05`** | **`98.48 ± 0.14`** | **2.303** | **234.4** |

Trên tập test qua 3 seed, `micro_dw5` cải thiện **`test_acc` từ `98.45%` lên `98.77%`**, `shift2_acc` từ `95.26%` lên `98.74%`, và đặc biệt **`shift4_acc` tăng vọt `+35.53` điểm %** (từ `62.95%` lên `98.48%` với độ lệch chuẩn chỉ `0.14%`), trong khi kích thước mô hình giảm từ `9,098` xuống chỉ còn **`1,896` tham số**.

- **Rủi ro khi triển khai thực tế:**
  1. **Biến dạng ngoài phân phối (OOD) ngoài phép dịch chuyển:** Mô hình chỉ được kiểm chứng với chữ số đơn nền đen sạch và phép dịch chuyển tịnh tiến (`±2` lúc train, `+4` lúc test); nếu ảnh thực tế có xoay mạnh, co giãn tỷ lệ, nhiễu nền/độ tương phản khác hoặc nhiều chữ số chạm nhau, độ chính xác có thể giảm đáng kể (đặc biệt do GAP loại bỏ vị trí tuyệt đối nên dễ nhạy với nhiễu nền toàn khung).
  2. **Độ trễ CPU cao hơn (~3.1×):** Dù số tham số rất nhỏ (`1,896`), việc tách nhiều lớp `Depthwise 5×5 + Pointwise + BatchNorm` làm tăng số lần gọi kernel trên batch=1 CPU (`p95 = 2.303 ms` so với `0.736 ms` của CNN gốc); khi triển khai thực tế cần fuse `Conv+BN` hoặc lượng tử hóa để tối ưu độ trễ.

---

## 5. Bonus Bước 4 · Tiny DDPM / DDIM Diffusion (`TinyUNet`, 349,633 params)

Huấn luyện `TinyUNet` (CNN U-Net + Self-Attention viết tay ở độ phân giải `7×7`, `T = 200`, `3 epochs`, `n_train = 55,000`, `train_s = 640.4s` trên CPU, loss giảm `0.1323 → 0.0423 → 0.0364`). Lấy mẫu 64 ảnh cùng seed 0 với `ddim_eta1` từ [diffusion.csv](diffusion.csv):

| Số lần gọi mạng (NFE) | Ảnh mẫu | Thời gian 64 ảnh (`seconds_for_64`) | `ms_per_call` | Tốc độ so với 200 bước | Quan sát chất lượng ảnh |
|---:|---|---:|---:|---:|---|
| **200** | `samples_200.png` | **14.92 s** | 74.6 ms | 1.0× | Nét trắng rõ, nền đen sạch, nhiều chữ số (0, 1, 3, 4, 6, 7, 9) nhận diện tốt. |
| **20** | `samples_20.png` | **1.43 s** | 71.6 ms | **10.4× nhanh hơn** | Nền vẫn sạch, hình dáng chữ tương đương 200 bước — điểm cân bằng chất lượng/tốc độ rất tốt. |
| **5** | `samples_5.png` | **0.35 s** | 70.5 ms | **42.6× nhanh hơn** | Bước nhảy khử nhiễu quá lớn làm chữ mờ viền, đứt nét, nhiều mẫu méo và còn nhiễu xám nhẹ. |

**Nhận xét:** Thời gian trên mỗi lần gọi U-Net gần như hằng số (`~70.5–74.6 ms` cho batch 64), nên tổng độ trễ sinh ảnh **tỉ lệ tuyến tính với số lần gọi mạng** (`14.92s → 1.43s → 0.35s`). DDIM giúp rút ngắn 10× số bước (từ 200 xuống 20) mà gần như giữ nguyên chất lượng thị giác, nhưng ép xuống 5 bước vượt quá khả năng xấp xỉ tuyến tính của bộ giải ngược, làm giảm rõ rệt độ sắc nét của ảnh sinh ra.
