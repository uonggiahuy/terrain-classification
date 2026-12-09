# Báo cáo Re-Audit & Đồng bộ Dataset Split V2 (`dataset_reaudit_v2.md`)

**Ngày kiểm tra:** 2026-12-03
**Môi trường kiểm tra:** Conda `ML-terrain` (Python 3.11.18), chạy streaming chunked read-only trên toàn bộ 136.060 dòng.
**Phạm vi:** Kiểm tra thực tế `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv`, đối chiếu với file cũ `data/datasets/features_hsv_lbp_hog-001.csv` (legacy `v1`), kiểm tra tương thích với `rugd_features.py`, `src/features/`, và hai manifest CNN tại `data/datasets/results_CNN/rugd_cnn_output/`.

---

## 1. Cấu trúc thư mục thực tế trong `data/datasets/`

```text
data/datasets/
├── features_hsv_lbp_hog-001.csv                # Legacy v1 CSV (2.720.972.767 bytes) — giữ nguyên read-only, không dùng mặc định
├── results_CNN/
│   ├── __results___files/__results___7_0.png
│   ├── rugd_cnn_output.zip                     # 1.806.476 bytes
│   └── rugd_cnn_output/
│       ├── manifest_full.csv                   # 14.119.515 bytes (136.060 dòng)
│       ├── manifest_reduced.csv                # 9.426.882 bytes (90.806 dòng)
│       ├── patch_counts_cnn.csv
│       ├── sampling_config.json
│       ├── sequence_splits_new.csv             # 18 sequences (v2)
│       ├── train_distribution_cnn.png
│       └── train_sequence_coverage.csv
├── results_ML/
│   ├── __results___files/__results___5_0.png
│   └── rugd_knn_output/
│       ├── features_hsv_lbp_hog_new_split.csv  # 2.720.823.883 bytes (136.060 dòng, v2)
│       ├── patch_counts_new.csv
│       ├── patch_distribution_new.png
│       ├── rugd_features.py                    # 3.699 bytes
│       ├── rugd_knn_inputs.zip                 # 1.125.082.700 bytes
│       └── sequence_splits_new.csv             # 18 sequences (v2)
└── rugd_data/                                  # 136.060 RGB 64×64 PNG patches + manifest.csv + sequence_splits.csv (v1)
```

---

## 2. Kết quả Audit file feature CSV mới (`features_hsv_lbp_hog_new_split.csv`)

- **Kích thước file:** **2.720.823.883 bytes** (~2.53 GiB).
- **Số dòng dữ liệu:** **136.060** (không tính header).
- **Tổng số cột:** **1.831** (0 tên cột trùng lặp):
  - **9 cột metadata:** `patch_path`, `split`, `sequence`, `frame`, `x`, `y`, `size`, `label`, `purity`.
  - **1.822 cột đặc trưng:**
    - `hsv_h_00..15`, `hsv_s_00..15`, `hsv_v_00..15`: **48 chiều**.
    - `lbp_00..09`: **10 chiều**.
    - `hog_0000..1763`: **1.764 chiều**.
- **Kiểu dữ liệu & Tính toàn vẹn (quét 100% 136.060 dòng):**
  - Giá trị thiếu (`""`), `NaN`, `Inf`, `float32 overflow`: **0**.
  - `patch_path` trùng lặp: **0**.
  - Nhãn không hợp lệ (ngoài `{asphalt, dirt, grass, gravel, rock}`): **0**.
  - `split` không hợp lệ (ngoài `{train, val, test}`): **0**.
  - Định dạng `patch_path` sai cấu trúc `patches/<old_split>/<label>/<sequence>/<frame>_x...png` hoặc đường dẫn tuyệt đối: **0**.
  - File ảnh PNG bị thiếu trên đĩa (`data/datasets/rugd_data/<patch_path>`): **0 / 136.060**.
  - `size != 64` hoặc `purity ∉ [0.8, 1.0]`: **0**.
- **Khả năng dùng chung cho KNN, SVM, Random Forest (chưa qua transform fitted riêng):**
  - `min(feature) = 0.00000000`, `max(feature) = 1.00000000`, số dòng có giá trị âm = **0**.
  - Tất cả **136.060 / 136.060** dòng đều có tổng từng kênh HSV = `1.0` (`hsv_sum_err = 0`) và tổng vector LBP = `1.0` (`lbp_sum_err = 0`).
  - **Kết luận:** Đây là **đặc trưng HSV + LBP + HOG nguyên bản (raw, unscaled)**, chưa áp dụng `StandardScaler`, `PCA` hay transform fitted trên Val/Test. Dùng chung hoàn toàn hợp lệ cho **KNN, SVM và Random Forest** (mỗi mô hình tự fit `StandardScaler` hoặc pipeline trên Train).
- **Khớp `patch_counts_new.csv` và `sequence_splits_new.csv`:** **100% khớp**.

---

## 3. So sánh toàn diện CSV cũ (`v1`) vs CSV mới (`v2`)

| Tiêu chí so sánh (136.060 dòng) | Kết quả thực đo |
| --- | --- |
| Header 1.831 cột (`NEW == OLD`) | **True** (khớp tuyệt đối thứ tự và tên cột) |
| Thứ tự dòng (`row_order_identical`) | **True** |
| Số patch thiếu hoặc thêm giữa 2 file | **0** (`missing_in_new = 0`, `missing_in_old = 0`) |
| Sai khác ở 8 cột metadata ngoài `split` | **0 / 136.060** |
| Số dòng đổi giá trị cột `split` | **41.713** (`creek`: 14.679, `trail-3`: 11.887, `trail-4`: 15.147) |
| Khớp **string hash** toàn bộ 1.822 feature strings | **136.060 / 136.060** (`str_hash_mismatches = 0`) |
| Khớp **float64 byte hash** toàn bộ 1.822 vector | **136.060 / 136.060** (`f64_hash_mismatches = 0`) |
| Giải thích chênh lệch kích thước file (-148.884 bytes) | CSV cũ dùng CRLF (`-136.061` bytes sang LF) + đổi chuỗi split (`+29.358` `creek` val→train, `-11.887` `trail-3` train→test, `-30.294` `trail-4` train→val) = `-148.884` bytes chính xác |

**Kết luận:** File `features_hsv_lbp_hog_new_split.csv` **chỉ remap cột `split` từ `v1` sang `v2`**, giữ nguyên từng ký tự giá trị số của 1.822 đặc trưng. Không trích xuất lại đặc trưng và không có sai số floating-point phát sinh.

---

## 4. Tương thích trích xuất đặc trưng khi Inference (`rugd_features.py` vs `src/features/`)

Đối chiếu trực tiếp `data/datasets/results_ML/rugd_knn_output/rugd_features.py` với `src/features/feature_extractor.py` (`FeatureExtractor`) và 15 patch ảnh thật (5 lớp × 3 split):
- Thứ tự và tên **1.822 feature columns** (`FEATURE_NAMES` vs `FeatureExtractor.get_feature_names()`): **khớp 100% (`True`)**.
- Sai khác lớn nhất giữa `FeatureExtractor` và `rugd_features.py` (`float32`): **`0.000e+00`** (giống hệt về mặt số học).
- Sai khác lớn nhất so với giá trị lưu trong `features_hsv_lbp_hog_new_split.csv`: **`2.188e-08`** (**15/15** đạt `np.allclose(rtol=1e-5, atol=1e-7)` — chỉ là sai số làm tròn text thập phân khi ghi CSV).
- Lưu ý nhỏ khi inference ảnh mới: `rugd_features.py` có `exif_transpose` + `resize((64, 64), BILINEAR)`, còn `FeatureExtractor` kiểm tra nghiêm ngặt đầu vào phải đúng `uint8 (64, 64, 3)` RGB; trên patch 64×64 PNG của RUGD cả hai cho kết quả trùng khớp `0.0`.

---

## 5. Đối chiếu toàn bộ 18 Sequence & Phân bố Train / Val / Test

### 5.1. Bảng đối chiếu 18 Sequence (`v1` vs `ML v2` vs `CNN v2`)

`results_ML/rugd_knn_output/sequence_splits_new.csv` và `results_CNN/rugd_cnn_output/sequence_splits_new.csv` **trùng khớp 100% (`True`)**:

| Sequence | Split `v1` | ML `v2` thực tế | CNN `v2` thực tế | Khớp `ML v2 == CNN v2` | Số patch |
| --- | --- | --- | --- | --- | ---: |
| `creek` | `val` | **`train`** | **`train`** | Khớp | 14.679 |
| `trail-3` | `train` | **`test`** | **`test`** | Khớp | 11.887 |
| `trail-4` | `train` | **`val`** | **`val`** | Khớp | 15.147 |
| `park-1`, `park-2`, `trail`, `trail-5`, `trail-7`, `trail-10`, `trail-12`, `trail-13`, `trail-14`, `trail-15` | `train` | `train` | `train` | Khớp (10/10) | — |
| `park-8`, `village` | `val` | `val` | `val` | Khớp (2/2) | — |
| `trail-6`, `trail-9`, `trail-11` | `test` | `test` | `test` | Khớp (3/3) | — |

Đối chiếu từng `patch_path` giữa `features_hsv_lbp_hog_new_split.csv` và `manifest_full.csv`: **136.060 / 136.060** dòng khớp `split` và `label` (`0` mismatch, `0` missing, `0` duplicate).

### 5.2. Phân bố số lượng mẫu thực tế (khớp 100% bảng tham chiếu dự kiến)

| Tập dữ liệu | Train | Val | Test | Tổng |
| --- | ---: | ---: | ---: | ---: |
| **Traditional ML mới (`v2`)** | **79.392** | **26.350** | **30.318** | **136.060** |
| **CNN Full (`v2`)** | **79.392** | **26.350** | **30.318** | **136.060** |
| **CNN Reduced (`v2`)** | **34.138** | **26.350** | **30.318** | **90.806** |

Phân bố từng lớp của **Traditional ML mới** & **CNN Full** (cả 5 lớp):

| Class (`CLASS_MAPPING`) | Train | Val | Test | Tổng |
| --- | ---: | ---: | ---: | ---: |
| `asphalt` (`0`) | 3.021 | 1.712 | 1.363 | 6.096 |
| `dirt` (`1`) | 221 | 43 | 111 | 375 |
| `grass` (`2`) | 54.917 | 20.463 | 19.719 | 95.099 |
| `gravel` (`3`) | 12.734 | 4.080 | 9.010 | 25.824 |
| `rock` (`4`) | 8.499 | 52 | 115 | 8.666 |
| **Tổng** | **79.392** | **26.350** | **30.318** | **136.060** |

*(Ghi chú: `CNN Reduced` có Train: `asphalt=3.021`, `dirt=221`, `grass=15.000`, `gravel=7.397`, `rock=8.499`; Val và Test giữ nguyên y hệt bảng trên).*

---

## 6. Ma trận kiểm tra Data Leakage (ML mới vs CNN Full & CNN Reduced)

| Cấp độ kiểm tra | `ML_tr ∩ CNN_val` | `ML_tr ∩ CNN_te` | `CNN_tr ∩ ML_val` | `CNN_tr ∩ ML_te` | `ML_val ∩ ML_te` | `CNN_val ∩ CNN_te` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Patch path (vs CNN Full)** | **0** | **0** | **0** | **0** | **0** | **0** |
| **Sequence (vs CNN Full)** | **0** | **0** | **0** | **0** | **0** | **0** |
| **Sequence + Frame (vs CNN Full)** | **0** | **0** | **0** | **0** | **0** | **0** |
| **Patch path (vs CNN Reduced)** | **0** | **0** | **0** | **0** | **0** | **0** |
| **Sequence (vs CNN Reduced)** | **0** | **0** | **0** | **0** | **0** | **0** |
| **Sequence + Frame (vs CNN Reduced)** | **0** | **0** | **0** | **0** | **0** | **0** |

Kiểm tra bất biến tập hợp:
- `ML_val == CNN_full_val == CNN_reduced_val`: **True** (**26.350** patch trùng khớp tuyệt đối).
- `ML_test == CNN_full_test == CNN_reduced_test`: **True** (**30.318** patch trùng khớp tuyệt đối).
- `CNN_reduced_train ⊆ CNN_full_train`: **True** (`34.138 <= 79.392`).

---

## 7. Acceptance Criteria (13 tiêu chí)

| # | Tiêu chí | Trạng thái | Bằng chứng thực đo |
| --- | --- | --- | --- |
| 1 | Feature CSV mới đọc được | **PASS** | Đọc streaming thành công 136.060 dòng × 1.831 cột |
| 2 | Metadata và feature schema hợp lệ | **PASS** | 9 metadata + 1.822 features (48+10+1764), 0 NaN/Inf/missing/dup |
| 3 | Feature extraction tương thích với inference | **PASS** | `FeatureExtractor` vs `rugd_features.py` diff = `0.0`; 15/15 `allclose` với CSV |
| 4 | Patch paths hợp lệ | **PASS** | 136.060/136.060 file tồn tại trên đĩa; format hợp lệ |
| 5 | Class mapping nhất quán | **PASS** | Canonical `{asphalt: 0, dirt: 1, grass: 2, gravel: 3, rock: 4}` trong `configs/dataset.yaml` |
| 6 | Sequence split ML và CNN nhất quán | **PASS** | 18/18 sequence khớp; 136.060/136.060 patch khớp `split` |
| 7 | Không có Data Leakage giữa Train và Validation/Test | **PASS** | Toàn bộ giao ở 3 cấp độ (`patch_path`, `sequence`, `seq+frame`) = **0** |
| 8 | Validation chung giống nhau tuyệt đối | **PASS** | `ML_val == CNN_full_val == CNN_reduced_val` = **26.350** |
| 9 | Test chung giống nhau tuyệt đối | **PASS** | `ML_test == CNN_full_test == CNN_reduced_test` = **30.318** |
| 10 | CNN Full và Reduced vẫn hợp lệ | **PASS** | `34.138 ⊆ 79.392` train, cùng Val/Test, 0 duplicate |
| 11 | Config trỏ đúng dataset mới | **PASS** | `configs/dataset.yaml` và `knn/svm/random_forest/features.yaml` đã cập nhật |
| 12 | Không còn stale path ảnh hưởng đến runtime | **PASS** | Đã thay toàn bộ `results (1)` bằng `results_CNN/` và mặc định `results_ML/` |
| 13 | Existing unit tests và smoke tests pass | **PASS** | `unittest discover -s tests -v`: **Ran 12 tests, OK** |

---

## 8. Đường dẫn & Danh sách file đã cập nhật

- **Đường dẫn mặc định mới:**
  - Traditional ML CSV: `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv` (file `data/datasets/features_hsv_lbp_hog-001.csv` giữ nguyên là legacy `v1` archive).
  - CNN Output Dir: `data/datasets/results_CNN/rugd_cnn_output/` (`manifest_full.csv`, `manifest_reduced.csv`, `sequence_splits_new.csv`).
- **Danh sách file chỉnh sửa / tạo mới:**
  - Configs: `configs/dataset.yaml`, `configs/features.yaml`, `configs/knn.yaml`, `configs/svm.yaml`, `configs/random_forest.yaml`.
  - Code: `src/features/dataset_features.py`, `src/features/hog.py`.
  - Docs & Skills: `AGENTS.md`, `README.md`, `.agents/skills/{rugd-data-pipeline,terrain-feature-engineering,traditional-ml-experiments,cnn-training}/SKILL.md`.
  - Reports: `reports/architecture.md`, `reports/dataset_compatibility_audit.md`, `reports/project_refactor_report.md`, `reports/dataset_reaudit_v2.md`.
  - Tests: `tests/test_features.py`, `tests/test_smoke.py`, `tests/test_templates.py`.

---

## 9. Kết quả kiểm thử thực tế & Lưu ý còn lại

Chạy kiểm thử trên `/home/choconadyne/miniconda3/envs/ML-terrain/bin/python` (Python 3.11.18):
- `python -m compileall -q src tests`: **PASS** (exit code 0).
- `python -m unittest discover -s tests -v`: **PASS — Ran 12 tests, OK** (`test_features.py` [5 tests, gồm `test_v2_logical_split_decoupled_from_physical_folder`], `test_smoke.py` [4 tests], `test_templates.py` [3 tests]).
- `configs/dataset.yaml` path resolution: **20/20 paths `exists=True`** (bao gồm `results_ML/rugd_knn_output/` và `results_CNN/rugd_cnn_output/`).
- `read_metadata` smoke check trên `manifest_full.csv` + `sequence_splits_new.csv`: **136.060 dòng** (`train=79.392`, `val=26.350`, `test=30.318`), 0 lỗi.
- Stale reference scan (`results (1)` trong `configs/`, `src/`, `AGENTS.md`, `README.md`, `.agents/skills/`): **0 stale runtime/doc references** (chỉ còn assertion `assertNotIn("results (1)", ...)` trong `tests/test_templates.py`).
- Markdown link check (`README.md`, `AGENTS.md`, `reports/*.md`): **0 broken links**.
- `git diff --check`: **PASS** (exit code 0).

### Lưu ý kỹ thuật / rủi ro phi-leakage cần lưu ý khi training
- **Mất cân bằng lớp & độ phủ sequence của `rock`/`dirt`:** `rock` chỉ nằm ở 1 sequence mỗi split (`creek` train=8.499, `trail-4` val=52, `trail-6` test=115); `dirt` rất ít mẫu (221/43/111). Bắt buộc dùng **Macro-F1** làm metric chọn model và báo cáo **Balanced Accuracy** + per-class Precision/Recall/F1.
- **SVM Soft Voting:** Cần bật `probability=True` hoặc `CalibratedClassifierCV` (fit trên Train/CV) trước khi kết hợp Ensemble Soft Voting.
- **Isaac Sim:** Chưa kiểm tra phiên bản simulator và robot USD assets trên máy triển khai demo.

---

## 10. Trả lời 6 câu hỏi tổng kết

1. **File feature mới của Dũng có thực sự sử dụng cùng split v2 với CNN không?**
   **Có.** Đã kiểm chứng trên 100% 136.060 dòng: khớp 18/18 sequence và khớp 136.060/136.060 `patch_path` với `manifest_full.csv`.
2. **Bốn mô hình đã có thể sử dụng tập Validation và Test chung chưa?**
   **Có.** Cả 4 mô hình (KNN, SVM, Random Forest, Custom CNN Full/Reduced) dùng chung chính xác **26.350** patch Validation và **30.318** patch Test.
3. **Data Leakage blocker từ lần audit trước đã được giải quyết chưa?**
   **Đã giải quyết hoàn toàn.** Mọi tập giao Train vs Validation/Test ở cả 3 cấp độ (`patch_path`, `sequence`, `sequence+frame`) đều bằng **0**.
4. **Có cần chạy lại feature extraction không?**
   **Không.** Toàn bộ 136.060 vector đặc trưng trong `features_hsv_lbp_hog_new_split.csv` trùng khớp tuyệt đối (136.060/136.060 string & float64 hash) với file gốc và `FeatureExtractor` / `rugd_features.py`.
5. **Có cần thực hiện migration v1 sang v2 nữa không?**
   **Không.** File `features_hsv_lbp_hog_new_split.csv` đã là bản `v2` hoàn chỉnh; chỉ cần giữ file `features_hsv_lbp_hog-001.csv` làm bản lưu trữ lịch sử `v1` và trỏ các pipeline mới vào file `v2`.
6. **Repository đã sẵn sàng để cả nhóm bắt đầu training chính thức chưa?**
   **Sẵn sàng.** Huy (`train_cnn.ipynb`), Dũng (`train_knn.ipynb`) và Phúc (`train_svm.ipynb`, `train_random_forest.ipynb`) có thể bắt đầu huấn luyện chính thức trên cùng chuẩn split `v2` và canonical `class_mapping`.
