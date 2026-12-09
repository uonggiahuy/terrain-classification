# Báo cáo Triển khai Custom CNN Pipeline (`cnn_implementation_report.md`)

> [!NOTE]
> **Cập nhật sau Code Review (2026-12-03):** Đã xử lý bổ sung 6 điểm review kỹ thuật (LossAccumulator cho weighted loss, `train_unweighted_loss` vs `val_loss`, hyperparameter overrides `None` theo YAML, tách tracking `to_best` vs `total` & `run_status`, sửa lỗi `map_location='cuda'` khi restore RNG states, và thêm các guard an toàn cho evaluation/test). Xem chi tiết tại [cnn_code_review_fixes.md](cnn_code_review_fixes.md).

**Ngày hoàn thiện:** 2026-12-03
**Người phụ trách:** Uông Gia Huy (Team Leader — Custom CNN)
**Trạng thái:** Đã triển khai hoàn chỉnh kiến trúc, Data Pipeline, Notebook-first Training, Checkpoint/Resume, Evaluation, Ensemble Export & Smoke Tests; **chưa chạy training chính thức (`EXP01`–`EXP04`)** và **chưa chạy Test Evaluation** theo chính sách bàn giao (`RUN_TRAINING = False`, `RUN_TEST_EVALUATION = False`).

---

## 1. Xác minh môi trường & GPU thực tế

Kiểm tra trực tiếp trên interpreter `/home/choconadyne/miniconda3/envs/ML-terrain/bin/python`:
- **OS / CPU:** `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`, `20` CPU cores, `23 GiB` RAM.
- **Python / PyTorch:** Python `3.11.18`, PyTorch `2.15.0+cu132`, Torchvision `0.29.2+cu132`, CUDA runtime `13.2`.
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (**7.62 GiB VRAM**, Compute Capability `8.9`, `torch.cuda.is_available() == True`).
- **Jupyter kernelspec:** `python3` (`/home/choconadyne/miniconda3/envs/ML-terrain/share/jupyter/kernels/python3`).
- **Benchmark GPU AMP (`TerrainCNN`, 64×64 RGB):**
  - `BS = 64` *(baseline mặc định)*: `5.09 ms/step` | `peak_allocated = 117.25 MB` | `peak_reserved = 167.77 MB`.
  - `BS = 128`: `10.38 ms/step` | `peak_allocated = 217.74 MB` | `peak_reserved = 369.10 MB`.
  - `BS = 256`: `20.36 ms/step` | `peak_allocated = 427.46 MB` | `peak_reserved = 700.45 MB`.
- **Đề xuất DataLoader:** `batch_size = 64`, `num_workers = 4`, `pin_memory = True`, `persistent_workers = True`, `AMP = True` (chiếm chưa tới 2.2% tổng VRAM 7.62 GiB).

---

## 2. Kiến trúc Custom CNN (`src/models/cnn.py`)

Class `TerrainCNN(nn.Module)` khởi tạo từ đầu (không dùng pretrained model / transfer learning), cấu hình được `filters`, `dropout`, `num_classes`, `forward()` trả về raw logits tương thích trực tiếp `CrossEntropyLoss`:

| Stage | Output Shape (`BS=64`) | Số tham số |
| --- | --- | ---: |
| Input (`RGB uint8 -> float32 normalized`) | `(64, 3, 64, 64)` | 0 |
| Block 1: `Conv2d(3→32, 3×3, p=1) → BN → ReLU → MaxPool2d(2)` | `(64, 32, 32, 32)` | 960 |
| Block 2: `Conv2d(32→64, 3×3, p=1) → BN → ReLU → MaxPool2d(2)` | `(64, 64, 16, 16)` | 18.624 |
| Block 3: `Conv2d(64→128, 3×3, p=1) → BN → ReLU → MaxPool2d(2)` | `(64, 128, 8, 8)` | 74.112 |
| Global Average Pooling (`AdaptiveAvgPool2d(1)`) | `(64, 128, 1, 1)` | 0 |
| `Flatten` | `(64, 128)` | 0 |
| `Dropout(0.3)` | `(64, 128)` | 0 |
| `Linear(128 → 5)` (logits) | `(64, 5)` | 645 |
| **Tổng cộng (`total_parameters == trainable_parameters`)** | — | **94.341** |

Ngoài ra `src/models/cnn.py` cung cấp `build_cnn(architecture_config)` (khôi phục model độc lập với notebook) và `CNNPatchPredictor(BasePatchPredictor)` trả về đúng hợp đồng `{predicted_class, predicted_class_index, confidence, probabilities}` để ghép nối với Ensemble và Realtime/Isaac Sim sau này.

---

## 3. Dataset Loading, Normalization, Augmentation & Class Weights (`src/models/cnn_utils.py`)

- **Manifest & Split V2:** `load_and_validate_cnn_manifest()` kiểm tra 0 rò rỉ sequence/frame, 0 trùng lặp `patch_path`, đúng canonical `CLASS_MAPPING` (`asphalt: 0, dirt: 1, grass: 2, gravel: 3, rock: 4`). `RUGDPatchDataset` lọc **nghiêm ngặt theo cột `split`** trong `manifest_full.csv` / `manifest_reduced.csv` (không dùng `ImageFolder`, `random_split` hay tên thư mục vật lý — đã kiểm chứng `creek` nằm trong `train`, `trail-4` trong `val`, `trail-3` trong `test`).
- **Normalization Cache:** `get_or_compute_train_full_normalization()` tính `mean` và `std` theo pixel (float64 streaming) **chỉ trên tập Train Full (79.392 ảnh)**, lưu kèm `manifest_sha256` và `split_version` tại `data/processed/cnn_train_full_normalization_v2.json` để dùng chung cho cả `EXP01`–`EXP04`. *(Lưu ý: khi `RUN_TRAINING=False`, notebook dùng preview 256 ảnh nếu chưa có cache để không chặn quá trình mở/kiểm tra notebook; khi `RUN_TRAINING=True` hoặc `COMPUTE_FULL_NORM_STATS=True`, hệ thống tự tính đủ 79.392 ảnh và lưu cache trước khi train).*
- **Data Augmentation (Online, chỉ trên Train):** `RandomHorizontalFlip(p=0.5)` → `Pad(6, reflect) + RandomRotation(10°) + CenterCrop(64)` (tránh viền đen nhân tạo) → `ColorJitter(0.15, 0.15, 0.15, 0.02)` → `RandomApply([GaussianBlur(3, (0.1, 1.0))], p=0.15)`. Các cell preview lưu/khôi phục RNG states để không ảnh hưởng training.
- **Weighted CrossEntropy (`EXP04`):** `weights = 1 / sqrt(counts)` chuẩn hóa về mean `1.0`, tính strictly từ Train split của variant đang chạy. Trên `Reduced` Train (`asphalt=3021, dirt=221, grass=15000, gravel=7397, rock=8499`), vector weights thực tế là:
  - `asphalt (0)`: `0.783540`
  - `dirt (1)`: `2.896945`
  - `grass (2)`: `0.351634`
  - `gravel (3)`: `0.500736`
  - `rock (4)`: `0.467146`

---

## 4. Experiment Presets (`EXP01`–`EXP04`) & Ablation Study

Định nghĩa tập trung trong [configs/cnn.yaml](../configs/cnn.yaml) và điều khiển bởi một biến `EXPERIMENT_ID` ở Cell 5 của [src/training/train_cnn.ipynb](../src/training/train_cnn.ipynb):

| Experiment | Dataset Variant | Train Samples | Augmentation | Weighted Loss | Optimizer Steps / Epoch (`BS=64`) |
| --- | --- | ---: | --- | --- | ---: |
| `EXP01` (`full_baseline`) | `full` | 79.392 | `False` | `False` | 1.241 |
| `EXP02` (`reduced_baseline`) | `reduced` | 34.138 | `False` | `False` | 534 |
| `EXP03` (`reduced_aug`) | `reduced` | 34.138 | `True` | `False` | 534 |
| `EXP04` (`reduced_aug_weighted`) | `reduced` | 34.138 | `True` | `True` | 534 |

*Lưu ý khoa học:* `Full` có 1.241 steps/epoch còn `Reduced` có 534 steps/epoch khi giữ nguyên `EPOCHS=30`; cần phân tích chênh lệch số gradient updates và training time khi viết Ablation Study.

---

## 5. Cấu trúc Notebook `src/training/train_cnn.ipynb` & Danh sách file đã sửa/tạo

Notebook gồm **44 cells** chia thành **6 PHẦN** tuần tự:
- **PHẦN I — SETUP:** Giới thiệu, kiểm tra GPU/CUDA, import & tìm `PROJECT_ROOT`, Cell cấu hình tập trung (`EXPERIMENT_ID`, `RUN_TRAINING`, `RUN_TEST_EVALUATION`, `RESUME_TRAINING`), seed.
- **PHẦN II — DATA PREPARATION:** Đọc config & manifests Full/Reduced, kiểm tra rò rỉ, biểu đồ phân bố lớp + giải thích lý do mất cân bằng/Rock coverage, lưới ảnh mẫu 5 lớp, Normalization Train Full, Preview Augmentation, `RUGDPatchDataset` & batch check.
- **PHẦN III — CNN MODEL:** `TerrainCNN`, sơ đồ shape từng tầng & 94.341 tham số, Loss + bảng Class Weights, Adam + AMP, Sanity check trên bản sao model.
- **PHẦN IV — TRAINING:** `train_one_epoch`, `validate_one_epoch`, `EarlyStopping(patience=7, metric=val_macro_f1)`, checkpoint save/load/resume compatibility, `fit()`, cell kích hoạt gated bởi `RUN_TRAINING`.
- **PHẦN V — EVALUATION:** Learning curves, load `best_model.pth`, Validation metrics + Confusion Matrix + Per-class F1, lưới ảnh Đúng/Sai/Low-confidence + Feature Maps (forward hooks), Test Evaluation gated bởi `RUN_TEST_EVALUATION`.
- **PHẦN VI — EXPORT & COMPARISON:** Kiểm tra file `validation_predictions.csv` (`prob_asphalt..prob_rock`) & `CNNPatchPredictor`, bảng so sánh thực đo `EXP01`–`EXP04` (ghi `Not Run` cho experiment chưa chạy).

**Danh sách file tạo mới / chỉnh sửa:**
- Sửa: [configs/cnn.yaml](../configs/cnn.yaml), [src/models/cnn.py](../src/models/cnn.py), [src/training/train_cnn.ipynb](../src/training/train_cnn.ipynb), [tests/test_smoke.py](../tests/test_smoke.py), [tests/test_templates.py](../tests/test_templates.py).
- Tạo mới: [src/models/cnn_utils.py](../src/models/cnn_utils.py), [tests/test_cnn.py](../tests/test_cnn.py), `results/figures/cnn/.gitkeep`, `results/predictions/cnn/.gitkeep`, [reports/cnn_implementation_report.md](cnn_implementation_report.md).

---

## 6. Kết quả Kiểm thử & Smoke Tests thực tế

1. **Offline Unit & Template Suite (`unittest discover -s tests -v`):**
   - **Ran 15 tests — OK** (`test_cnn.py` [3 tests], `test_features.py` [5 tests], `test_smoke.py` [4 tests], `test_templates.py` [3 tests]).
   - Bao gồm chạy tuần tự toàn bộ `train_cnn.ipynb` trong Python namespace sạch từ cả repo root lẫn `src/training/`.
2. **Live GPU & Real-Dataset Smoke + Tiny Overfit Test (chạy trong `TemporaryDirectory`, không lưu artifact giả vào repo):**
   - `manifest_full.csv` (`79.392 / 26.350 / 30.318`) & `manifest_reduced.csv` (`34.138 / 26.350 / 30.318`), `creek='train'`, `trail-4='val'`, `trail-3='test'`.
   - `DataLoader(batch_size=64, num_workers=4, pin_memory=True, persistent_workers=True)` trên ảnh PNG 64×64 thật hoạt động ổn định.
   - CUDA + AMP forward/backward với Weighted CrossEntropy (`EXP04`), save/load `best_model.pth`, `validate_resume_compatibility`, `build_predictions_dataframe`, `CNNPatchPredictor.from_checkpoint`: **PASS**.
   - **Tiny Overfit Test (128 patch Train thật trên CUDA, `lr=5e-3`):** Epoch 01 `loss=1.4237, acc=0.3906` → Epoch 10 `loss=0.1976, acc=0.9766` → Epoch 20 `loss=0.0437, acc=1.0000` → Epoch 30 `loss=0.0152, acc=1.0000`.
3. **Kiểm tra sạch artifact:** `checkpoints/cnn/`, `results/metrics/cnn/`, `results/figures/cnn/`, `results/predictions/cnn/` hiện chỉ chứa `.gitkeep` (không có kết quả/checkpoint giả). `data/datasets/` hoàn toàn nguyên vẹn.

---

## 7. Acceptance Criteria (25 tiêu chí)

| # | Tiêu chí | Trạng thái | Bằng chứng |
| --- | --- | --- | --- |
| 1 | Notebook hợp lệ | **PASS** | `nbformat.validate` & fresh execution từ root + `src/training/` pass |
| 2 | Notebook sử dụng đúng Conda environment | **PASS** | Xác minh `ML-terrain` Python 3.11.18, PyTorch `2.15.0+cu132`, kernelspec `python3` |
| 3 | Dataset Full load thành công | **PASS** | Load `manifest_full.csv` (`79.392 / 26.350 / 30.318`) thành công |
| 4 | Dataset Reduced load thành công | **PASS** | Load `manifest_reduced.csv` (`34.138 / 26.350 / 30.318`) thành công |
| 5 | Logical split v2 được sử dụng chính xác | **PASS** | `RUGDPatchDataset` đọc cột `split`; `creek=train`, `trail-4=val`, `trail-3=test` |
| 6 | Class mapping chính xác | **PASS** | Đọc từ `configs/dataset.yaml`: `{asphalt: 0, dirt: 1, grass: 2, gravel: 3, rock: 4}` |
| 7 | Normalization chỉ sử dụng Train Full | **PASS** | `compute_streaming_rgb_stats` & `get_or_compute_train_full_normalization` lọc `split=='train'` từ Full |
| 8 | Augmentation chỉ áp dụng Train | **PASS** | `build_cnn_transforms` giữ `eval_transform` deterministic cho Val/Test |
| 9 | Weighted Loss sử dụng đúng class counts | **PASS** | Tính `1/sqrt(counts)` từ Train split đang chạy, assert nếu lẫn Val/Test |
| 10 | EXP01–EXP04 được cấu hình chính xác | **PASS** | Kiểm chứng `resolve_experiment_config` cho cả 4 presets trong `test_cnn.py` |
| 11 | CNN forward pass thành công | **PASS** | `(B, 3, 64, 64) -> (B, 5)` raw logits trên cả CPU và CUDA |
| 12 | CNN backward pass thành công | **PASS** | Gradient & optimizer step pass trong unit test, sanity check và tiny overfit |
| 13 | CUDA hoạt động | **PASS** | `NVIDIA GeForce RTX 4060 Laptop GPU` thực thi forward/backward & tiny overfit |
| 14 | AMP hoạt động hoặc có fallback hợp lệ | **PASS** | `torch.amp.autocast('cuda')` + `GradScaler('cuda')` pass trên CUDA, tự tắt trên CPU |
| 15 | Training loop hoạt động trong smoke test | **PASS** | Smoke training + tiny overfit đạt `acc=1.0000` trên 128 mẫu thật |
| 16 | Validation loop hoạt động | **PASS** | `validate_one_epoch` chạy `inference_mode()` trả loss, Macro-F1 & probs |
| 17 | Checkpoint save/load thành công | **PASS** | `save_cnn_checkpoint`, `load_cnn_checkpoint`, `CNNPatchPredictor.from_checkpoint` pass |
| 18 | Resume logic được kiểm chứng | **PASS** | `validate_resume_compatibility` chấp nhận run khớp và từ chối run lệch preset |
| 19 | Metrics calculation đúng | **PASS** | `compute_classification_metrics` trên đủ 5 lớp canonical pass trong `test_cnn.py` |
| 20 | Prediction export tương thích Ensemble | **PASS** | `build_predictions_dataframe` xuất đủ 14 cột (`patch_path..prob_rock`), tổng probs ≈ 1.0 |
| 21 | Test Evaluation mặc định bị khóa | **PASS** | `RUN_TEST_EVALUATION = False` trong `train_cnn.ipynb` |
| 22 | Training chính thức mặc định chưa chạy | **PASS** | `RUN_TRAINING = False`, `RESUME_TRAINING = False`; `checkpoints/cnn/` trống |
| 23 | Existing unit tests pass | **PASS** | Tất cả 15/15 tests trong `tests/` pass |
| 24 | Không thay đổi dữ liệu nguồn | **PASS** | `data/datasets/` không bị chỉnh sửa |
| 25 | Không tạo checkpoint hoặc kết quả training chính thức giả | **PASS** | Chỉ có `.gitkeep` trong thư mục checkpoint/results của CNN |

---

## 8. Quyết định kỹ thuật, Giới hạn & Hạng mục chưa kiểm chứng

- **Quyết định kỹ thuật:** Dùng `Pad(6, reflect) + RandomRotation(10°) + CenterCrop(64)` để giữ nguyên kết cấu bề mặt 64×64 không bị viền đen; tách `criterion_eval` (unweighted) khỏi `criterion_train` (có thể weighted ở EXP04) để đường cong `val_loss` so sánh công bằng giữa 4 experiment; dùng `from_checkpoint` với `weights_only=False` chỉ cho artifact cục bộ tin cậy vì checkpoint đóng gói cả metadata kiến trúc & RNG states.
- **Hạng mục chưa kiểm chứng (có chủ đích theo phạm vi):** Kết quả hội tụ đủ 30 epoch của `EXP01`–`EXP04`, file cache chuẩn hóa đầy đủ 79.392 ảnh (`data/processed/cnn_train_full_normalization_v2.json` — sẽ tự động tính và lưu ngay khi chạy `EXP01` lần đầu), và điểm số cuối cùng trên tập Test.

---

## 9. Hướng dẫn từng bước cho Huy bắt đầu chạy EXP01–EXP04 (13 bước trực tiếp trong Notebook)

Bạn **không cần chạy lệnh terminal** để huấn luyện; hãy thao tác trực tiếp trong VS Code hoặc JupyterLab:

1. **Mở notebook:** Mở file `src/training/train_cnn.ipynb`.
2. **Chọn đúng Kernel:** Nhấn *Select Kernel* ở góc phải trên → chọn môi trường Conda **`ML-terrain`** (`/home/choconadyne/miniconda3/envs/ML-terrain/bin/python` — Python 3.11).
3. **Chọn `EXP01`:** Tại **Cell 5 (Central Experiment Configuration)**, kiểm tra:
   - `EXPERIMENT_ID = "EXP01"`
   - Lần đầu khảo sát trước khi train, bạn có thể để `RUN_TRAINING = False` và chạy tuần tự từ Cell 1 đến Cell 19.
4. **Chạy các cell theo thứ tự (Run All hoặc Shift+Enter từng cell):** Quan sát output của **Phần I–III**.
5. **Kiểm tra dữ liệu:** Xem bảng thống kê số mẫu `79.392 / 26.350 / 30.318`, biểu đồ mất cân bằng, ảnh mẫu 5 lớp và ảnh preview Augmentation ở **Phần II**.
6. **Kiểm tra CNN architecture:** Xem sơ đồ `TerrainCNN`, bảng shape từng tầng (`94.341` tham số) và GPU sanity check ở **Phần III**.
7. **Bật `RUN_TRAINING`:** Quay lại **Cell 5**, đổi `RUN_TRAINING = True` (giữ `RUN_TEST_EVALUATION = False`, `RESUME_TRAINING = False`).
8. **Bắt đầu training chính thức:** Chọn **Restart Kernel and Run All** (hoặc chạy lại từ Cell 5 đến hết). Lần chạy đầu tiên của `EXP01`, cell Normalization sẽ stream qua 79.392 ảnh Train Full một lần và lưu cache tại `data/processed/cnn_train_full_normalization_v2.json`; các lần `EXP02`–`EXP04` sau đó sẽ nạp tức thì từ cache.
9. **Quan sát kết quả:** Theo dõi thanh `tqdm` từng epoch, xem learning curves (`loss_curve.png`, `accuracy_curve.png`, `macro_f1_curve.png`) và các trường hợp đúng/sai/low-confidence ở **Phần V**. *(Nếu giữa chừng bị ngắt, đặt `RESUME_TRAINING = True` và điền `RESUME_RUN_ID = "<tên thư mục run>"` rồi chạy lại).*
10. **Load best checkpoint:** Hệ thống tự động nạp `best_model.pth` (theo `Validation Macro F1` cao nhất) ở **Phần V** để tính `validation_metrics.json` và xuất `validation_predictions.csv` cho Ensemble.
11. **Chuyển sang `EXP02`:** Đặt lại `RESUME_TRAINING = False`, `RESUME_RUN_ID = None`, đổi `EXPERIMENT_ID = "EXP02"` tại Cell 5, rồi chạy **Restart Kernel and Run All**.
12. **Tiếp tục `EXP03` và `EXP04`:** Lặp lại tương tự với `EXPERIMENT_ID = "EXP03"` rồi `EXPERIMENT_ID = "EXP04"`.
13. **So sánh Validation metrics & mở khóa Test (chỉ 1 lần cuối):** Ở **Phần VI**, xem bảng và biểu đồ so sánh `EXP01`–`EXP04`. Sau khi chọn xong cấu hình tốt nhất theo `Validation Macro F1`, đặt `RUN_TRAINING = False`, đặt `EVAL_RUN_ID = "<run_id tốt nhất>"` và `RUN_TEST_EVALUATION = True` để đánh giá **duy nhất 1 lần** trên tập Test và xuất `test_metrics.json` + `test_predictions.csv`.
