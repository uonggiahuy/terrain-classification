# Dataset Compatibility & Data Leakage Audit

> [!NOTE]
> **Cập nhật trạng thái (2026-12-03 — ĐÃ GIẢI QUYẾT BLOCKER):**
> Các mục 1–3 bên dưới ghi lại nguyên trạng kết quả audit lịch sử khi file Traditional ML vẫn ở split `v1` (`features_hsv_lbp_hog-001.csv`) và thư mục CNN tên cũ `results (1)/`.
> Sau khi Dũng bàn giao `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv` và cấu trúc thư mục được chuẩn hóa sang `results_ML/` & `results_CNN/`, lần **Re-Audit V2** đã xác nhận **0 Data Leakage**, giữ nguyên **136.060 vector đặc trưng gốc** và dùng chung **Validation (26.350) / Test (30.318)** giữa cả 4 mô hình. Xem **Phần B** cuối tài liệu và báo cáo chi tiết tại [dataset_reaudit_v2.md](dataset_reaudit_v2.md).

## Phần A — Kết quả Audit lịch sử (v1 vs v2)

**Ngày kiểm tra:** 2026-12-03
**Phạm vi:** Kiểm tra read-only toàn bộ dữ liệu nguồn `data/datasets/rugd_data/`, file feature Traditional ML `data/datasets/features_hsv_lbp_hog-001.csv`, và các manifest CNN tại `data/datasets/results (1)/rugd_cnn_output/` (nay đã đổi tên thư mục thành `data/datasets/results_CNN/rugd_cnn_output/`). Không thay đổi dữ liệu nguồn, không chạy lại preprocessing, không chạy lại feature extraction hoặc undersampling.

---

## 1. Kiểm chứng từng nguồn dữ liệu

### 1.1. Dataset ảnh patch nguồn (`data/datasets/rugd_data/`)
- Nguồn khai báo trong `config.json`: `WilliamBonilla62/RUGD`, revision `ee289541664a8346a869ef81eeca93a76f557120`, `seed = 42`, `export_size = 64`, `purity_threshold = 0.8`, `frame_count = 7436`.
- Tổng số patch trong `manifest.csv`: **136.060** ảnh PNG RGB 64×64 thuộc **18 sequence**, **5 lớp** (`grass`, `dirt`, `gravel`, `rock` ánh xạ từ `rock-bed`, `asphalt`).
- Kiểm tra thực tế trên ổ đĩa đối chiếu với `manifest_full.csv`: **0 / 136.060 file bị thiếu**.

### 1.2. File đặc trưng Traditional ML (`data/datasets/features_hsv_lbp_hog-001.csv`)
- Kích thước file: **2.720.972.767 bytes** (~2.53 GiB).
- Tổng số dòng dữ liệu: **136.060** (khớp 100% tập `patch_path` của `rugd_data/manifest.csv` và `manifest_full.csv`).
- Tổng số cột: **1.831 cột** = **9 cột metadata** (`patch_path`, `split`, `sequence`, `frame`, `x`, `y`, `size`, `label`, `purity`) + **1.822 cột đặc trưng**:
  - `hsv_h_00..15`, `hsv_s_00..15`, `hsv_v_00..15` (**48 chiều**).
  - `lbp_00..09` (**10 chiều**).
  - `hog_0000..1763` (**1.764 chiều**).
- Cột `split` hiện tại trong CSV: **khớp 100% từng dòng** với `rugd_data/manifest.csv` (tức **split cũ `v1`**, `train=91.747`, `val=25.882`, `test=18.431`).
- **Provenance HOG:** File `src/preprocessing/RUGD_Chuan_bi_KNN.ipynb` (cell 5) có chứa đầy đủ mã nguồn `rugd_features.py` xác nhận tham số HOG (`orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`), khớp với module tái tạo trong `src/features/hog.py` và kết quả kiểm tra 15/15 patch trong [feature_dataset_audit.md](feature_dataset_audit.md).

### 1.3. Manifests CNN (`data/datasets/results (1)/rugd_cnn_output/`)
Kiểm tra trực tiếp `manifest_full.csv`, `manifest_reduced.csv`, `sampling_config.json`, `sequence_splits_new.csv`, `patch_counts_cnn.csv` và `train_sequence_coverage.csv`:

- `sampling_config.json`: `caps = {"grass": 15000, "gravel": 8000}`, `per_frame_cap = 8`, `seed = 42`.
- **Số lượng mẫu thực tế đo được từ manifest:**

| Split | Class | Original (`v1`) | CNN Full (`v2`) | CNN Reduced (`v2`) |
| --- | --- | ---: | ---: | ---: |
| **train** | grass | 68.118 | 54.917 | 15.000 |
| **train** | dirt | 138 | 221 | 221 |
| **train** | gravel | 19.071 | 12.734 | 7.397 |
| **train** | rock | 52 | 8.499 | 8.499 |
| **train** | asphalt | 4.368 | 3.021 | 3.021 |
| **train** | **Tổng Train** | **91.747** | **79.392** | **34.138** |
| **val** | grass | 13.172 | 20.463 | 20.463 |
| **val** | dirt | 127 | 43 | 43 |
| **val** | gravel | 2.372 | 4.080 | 4.080 |
| **val** | rock | 8.499 | 52 | 52 |
| **val** | asphalt | 1.712 | 1.712 | 1.712 |
| **val** | **Tổng Val** | **25.882** | **26.350** | **26.350** |
| **test** | grass | 13.809 | 19.719 | 19.719 |
| **test** | dirt | 110 | 111 | 111 |
| **test** | gravel | 4.381 | 9.010 | 9.010 |
| **test** | rock | 115 | 115 | 115 |
| **test** | asphalt | 16 | 1.363 | 1.363 |
| **test** | **Tổng Test** | **18.431** | **30.318** | **30.318** |

- **Các khẳng định đã xác minh trên CNN manifests:**
  1. `set(orig_manifest['patch_path']) == set(manifest_full['patch_path'])` (136.060 patch, 0 trùng lặp, 0 sai khác về `label`, `sequence`, `frame`, `x`, `y`, `size`, `purity`).
  2. `manifest_reduced` là tập con chặt chẽ của `manifest_full` ở Train (`34.138 ⊂ 79.392`), và có **chính xác cùng tập Validation (26.350)** và **cùng tập Test (30.318)**.
  3. Trong từng manifest (`orig`, `cnn_full`, `cnn_red`), số sequence rò rỉ giữa các split = **0**, số frame rò rỉ giữa các split = **0**.
  4. **Cảnh báo `ImageFolder`:** Có tới **41.713 / 136.060 dòng (30,66%)** trong `manifest_full.csv` có tên thư mục cũ trong `patch_path` khác với cột `split` mới (ví dụ `patches/val/.../creek/...` nhưng `split = train`). Do đó **tuyệt đối cấm** dùng `ImageFolder` hoặc tách split theo đường dẫn thư mục.

---

## 2. Phân tích xung đột Sequence Split (`v1` vs `v2`) và Nguy cơ Data Leakage

### 2.1. Bảng đối chiếu 18 sequence

| Sequence | Split cũ (`v1`) | Split mới (`v2`) | Thay đổi? | Tổng số patch & phân bố lớp |
| --- | --- | --- | --- | --- |
| `creek` | `val` | `train` | **CÓ** | **14.679** (`rock`: 8.499, `grass`: 5.245, `gravel`: 809, `dirt`: 126) |
| `trail-3` | `train` | `test` | **CÓ** | **11.887** (`grass`: 5.910, `gravel`: 4.629, `asphalt`: 1.347, `dirt`: 1) |
| `trail-4` | `train` | `val` | **CÓ** | **15.147** (`grass`: 12.536, `gravel`: 2.517, `rock`: 52, `dirt`: 42) |
| `park-1`, `park-2`, `trail`, `trail-5`, `trail-7`, `trail-10`, `trail-12`, `trail-13`, `trail-14`, `trail-15` | `train` | `train` | Không | — |
| `park-8`, `village` | `val` | `val` | Không | — |
| `trail-6`, `trail-9`, `trail-11` | `test` | `test` | Không | — |

### 2.2. Ma trận rò rỉ dữ liệu nếu Traditional ML giữ `v1` và CNN dùng `v2`

| Tập giao gây rò rỉ | Số patch bị rò rỉ | Tác động khoa học |
| --- | ---: | --- |
| `v1_train ∩ v2_test` (`trail-3`) | **11.887** | **Nghiêm trọng (BLOCKER):** 39,2% tập Test của CNN (và **98,8% mẫu `asphalt` ở Test**, 1.347/1.363) đã nằm trong Train của Traditional ML! |
| `v1_train ∩ v2_val` (`trail-4`) | **15.147** | **Nghiêm trọng (BLOCKER):** 57,5% tập Validation của CNN (và **100% mẫu `rock` ở Val**, 52/52) đã nằm trong Train của Traditional ML! |
| `v2_train ∩ v1_val` (`creek`) | **14.679** | **Nghiêm trọng (BLOCKER):** 56,7% tập Val `v1` (và **100% mẫu `rock` ở Val `v1`**, 8.499/8.499) đã nằm trong Train của CNN! |
| `v2_train ∩ v1_test` | **0** | Không giao nhau. |

### 2.3. Kiểm tra phương án tìm tập đánh giá chung bằng phép giao (`v1 ∩ v2`)
- **Giao tập Test (`v1_test ∩ v2_test`):** Gồm `trail-6`, `trail-9`, `trail-11` (**18.431** patch: `grass`: 13.809, `gravel`: 4.381, `rock`: 115, `dirt`: 110, `asphalt`: **16**). Lớp `asphalt` chỉ còn 16 mẫu.
- **Giao tập Validation (`v1_val ∩ v2_val`):** Gồm `park-8`, `village` (**11.203** patch: `grass`: 7.927, `asphalt`: 1.712, `gravel`: 1.563, `dirt`: **1**, `rock`: **0**). **Hoàn toàn thiếu lớp `rock` và chỉ có 1 mẫu `dirt`** — không thể dùng để tune Ensemble hoặc chọn mô hình công bằng!

---

## 3. Kết luận BLOCKER & Phương án thống nhất

> [!CAUTION]
> **BLOCKER CHÍNH THỨC CHO SO SÁNH MÔ HÌNH VÀ ENSEMBLE:**
> Hiện tại file `data/datasets/features_hsv_lbp_hog-001.csv` vẫn lưu split `v1`, trong khi CNN dùng split `v2`. Nếu huấn luyện Traditional ML trên `v1` và CNN trên `v2`, **không tồn tại tập Validation chung hợp lệ** (thiếu hoàn toàn `rock`) và xảy ra **Data Leakage trực tiếp** khi đánh giá trên `v2_test`.
> Vì vậy, **cấm so sánh trực tiếp hoặc xây dựng Ensemble chính thức** cho tới khi cả 4 mô hình được huấn luyện và đánh giá trên cùng một split thống nhất.

### Phương án thống nhất đề xuất (không tính lại feature vector)
1. **Chọn `rugd_seq_split_v2` (`sequence_splits_new.csv`) làm chuẩn chung duy nhất:**
   - Lý do: `v2` đã giải quyết tình trạng `v1` chỉ có 52 mẫu `rock` ở Train (8.499 ở Val) và chỉ có 16 mẫu `asphalt` ở Test; đồng thời chính Dũng đã chuẩn bị notebook `src/preprocessing/RUGD_Chuan_bi_KNN.ipynb` để chuyển sang đúng 3 sequence này (`creek -> train`, `trail-4 -> val`, `trail-3 -> test`).
2. **Tái sử dụng 100% vector HSV+LBP+HOG hiện có:**
   - Không chạy lại feature extraction và không sửa trực tiếp file gốc `features_hsv_lbp_hog-001.csv`.
   - Khi đọc CSV (hoặc khi convert sang NPY trong bước tiếp theo), ánh xạ lại cột `split` dựa trên `sequence` theo `sequence_splits_new.csv` (hoặc join `patch_path` với `manifest_full.csv`), giữ nguyên 1.822 cột đặc trưng.
   - Lưu ý kỹ thuật: `src/features/dataset_features.py` (dòng 94) hiện kiểm tra `rel.parts[:4] == ('patches', row.split, row.label, row.sequence)` — cần cập nhật logic kiểm tra này khi chạy convert theo split `v2` vì thư mục vật lý `patches/<old_split>/` giữ nguyên tên cũ.
3. **Ảnh hưởng đến việc retrain:**
   - Hiện tại trong repository **chưa có checkpoint nào được train** (`checkpoints/` chỉ có `.gitkeep`). Do đó nếu cả nhóm thống nhất dùng `v2` ngay từ bây giờ, không có mô hình nào bị mất công sức retrain (ngoại trừ các file chạy thử cá nhân ngoài repo nếu thành viên đã train trên `v1`).
4. **Giới hạn dữ liệu cần lưu ý khi phân tích kết quả:**
   - Lớp `rock` chỉ xuất hiện chủ yếu trong **1 sequence cho mỗi split** (`train`: `creek` = 8.499; `val`: `trail-4` = 52; `test`: `trail-6` = 115) — độ tổng quát hóa theo scene của `rock` là hạn chế tự nhiên của bộ RUGD hiện có.
   - Lớp `dirt` rất hiếm (`train`=221, `val`=43, `test`=111), cần báo cáo **Macro-F1**, **Balanced Accuracy** và **per-class Recall/F1** thay vì chỉ nhìn Accuracy.
   - Thống nhất `class_mapping` chia sẻ trong `configs/dataset.yaml`: `asphalt: 0, dirt: 1, grass: 2, gravel: 3, rock: 4` (và luôn align theo tên lớp khi tích hợp Ensemble).

---

## Phần B — Re-Audit & Đồng bộ Split V2 (2026-12-03)

Chi tiết đầy đủ xem tại [dataset_reaudit_v2.md](dataset_reaudit_v2.md). Tóm tắt kết quả đối chiếu trực tiếp trên toàn bộ 136.060 dòng của `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv`:

1. **Toàn vẹn & Đặc trưng thô:** 136.060 dòng × 1.831 cột (9 metadata + 1.822 đặc trưng: 48 HSV + 10 LBP + 1.764 HOG), 0 NaN/Inf/missing/duplicate/invalid path, 0 file ảnh thiếu trên đĩa. Vector nằm nguyên ở dạng thô chưa scale (`min=0.0`, `max=1.0`, tổng mỗi kênh HSV = 1.0, tổng LBP = 1.0), dùng chung an toàn cho KNN, SVM và Random Forest.
2. **So sánh 100% với CSV `v1` cũ (`features_hsv_lbp_hog-001.csv`):** Thứ tự dòng giống hệt (`row_order_identical=True`), `meta_non_split_diffs=0`, `split_diffs=41.713` (`creek`, `trail-3`, `trail-4`), và **136.060 / 136.060 dòng khớp tuyệt đối cả string hash lẫn float64 byte hash** (`str_hash_mismatches=0`, `f64_hash_mismatches=0`). File mới thuần túy remap split từ `v1` sang `v2`, không trích xuất lại đặc trưng.
3. **Tương thích inference (`rugd_features.py` vs `src/features/`):** 1.822 tên cột khớp 100%; trên 15 ảnh mẫu (5 lớp × 3 split), `FeatureExtractor` vs `rugd_features.py` sai khác **`0.000e+00`** và so với CSV mới sai khác tối đa **`2.188e-08`** (15/15 `allclose`).
4. **Khớp Split V2 & 0 Data Leakage:** `results_ML/rugd_knn_output/sequence_splits_new.csv` khớp 100% `results_CNN/rugd_cnn_output/sequence_splits_new.csv` trên cả 18 sequence; đối chiếu theo từng `patch_path` với `manifest_full.csv` khớp 136.060/136.060 (`0` mismatch). Mọi tập giao `ML_train ∩ CNN_val`, `ML_train ∩ CNN_test`, `CNN_train ∩ ML_val`, `CNN_train ∩ ML_test`, `val ∩ test` đều bằng **0** ở cả 3 cấp độ (`patch_path`, `sequence`, `(sequence, frame)`) cho cả `CNN_Full` và `CNN_Reduced`.
5. **Tập đánh giá chung:** `ML_val == CNN_full_val == CNN_reduced_val` (**26.350 patch**) và `ML_test == CNN_full_test == CNN_reduced_test` (**30.318 patch**). **BLOCKER Data Leakage đã được giải quyết hoàn toàn.**

