# Báo cáo Code Review & Sửa lỗi Custom CNN (`cnn_code_review_fixes.md`)

**Ngày thực hiện:** 2026-12-03
**Phạm vi:** Rà soát và khắc phục 6 vấn đề kỹ thuật trước khi huấn luyện chính thức `EXP01`–`EXP04` trong `src/training/train_cnn.ipynb` và `src/models/cnn_utils.py`.
**Bảo toàn kiến trúc:** Giữ nguyên `TerrainCNN` (**94.341** trainable parameters), `configs/cnn.yaml` baseline, `EXP01`–`EXP04` presets, canonical split `v2`, dataset nguồn và mặc định `RUN_TRAINING = False`, `RUN_TEST_EVALUATION = False`, `RESUME_TRAINING = False`.

---

## 1. Correct Weighted Loss Aggregation

- **Vấn đề & Nguyên nhân:** Trước đây `train_one_epoch()` và `validate_one_epoch()` cộng dồn batch loss theo `loss.item() * batch_size` rồi chia cho `total_samples`. Cách này đúng cho `CrossEntropyLoss()` chuẩn nhưng **sai mẫu số** với `CrossEntropyLoss(weight=class_weights, reduction='mean')` (PyTorch chia tổng loss theo trọng số cho `sum(class_weights[targets])`, không phải `batch_size`), gây lệch giá trị epoch loss khi batch cuối nhỏ hơn hoặc phân bố lớp khác nhau giữa các batch.
- **Thay đổi thực hiện:**
  - Triển khai `LossAccumulator` trong [src/models/cnn_utils.py](../src/models/cnn_utils.py): tích lũy `numerator += batch_loss_mean * denom` và `denominator += denom` ở `float64`, trong đó `denom = float(w[targets].sum().item())` khi có `class_weights`, hoặc `targets.numel()` khi không có trọng số.
  - Cập nhật `train_one_epoch()` và `validate_one_epoch()` trong [src/training/train_cnn.ipynb](../src/training/train_cnn.ipynb) sử dụng `LossAccumulator`.
  - Giữ nguyên công thức `1 / sqrt(class_counts)` chuẩn hóa về mean `1.0`.
- **Kiểm chứng:** `test_weighted_loss_aggregation_exact_equivalence` kiểm tra trên 4 batch lệch kích thước (`5, 13, 2, 11`) và phân bố lớp khác nhau: `LossAccumulator.compute()` trùng khớp `nn.CrossEntropyLoss(weight=w)(all_logits, all_targets)` tới `1e-6`, trong khi trung bình theo `batch_size` bị lệch `> 1e-2`.

---

## 2. Comparable Training and Validation Loss

- **Vấn đề & Nguyên nhân:** Ở `EXP04`, `train_loss` là Weighted CrossEntropy còn `val_loss` là Standard CrossEntropy không trọng số, nên không thể đặt lên cùng một đồ thị để đánh giá overfit/underfit.
- **Thay đổi thực hiện:**
  - `train_one_epoch()` tính đồng thời `train_objective_loss` (loss dùng cho backpropagation) và `train_unweighted_loss` (tính từ `criterion_eval(logits.detach().float(), targets)` trong `torch.no_grad()` — không thêm forward pass, không ảnh hưởng gradient).
  - `validate_one_epoch()` tính `val_loss` (unweighted) và optional `val_weighted_loss` (khi dùng Weighted Loss).
  - Biểu đồ `loss_curve.png` luôn vẽ **`train_unweighted_loss` vs `val_loss`** (cùng định nghĩa CrossEntropy chuẩn), kèm ghi chú Markdown giải thích sự khác biệt giữa `model.train()` (cập nhật trọng số, Dropout, Augmentation) và `model.eval()` (cố định trọng số, transform deterministic). Khi có `val_weighted_loss`, notebook vẽ thêm `weighted_loss_curve.png` riêng.

---

## 3. YAML Single Source of Truth

- **Vấn đề & Nguyên nhân:** Cell cấu hình tập trung trong `train_cnn.ipynb` trước đây đặt giá trị số mặc định cứng (`EPOCHS = 30`, `BATCH_SIZE = 64`, ...) lặp lại `configs/cnn.yaml`.
- **Thay đổi thực hiện:**
  - Đặt toàn bộ 11 hyperparameter overrides trong Cell 5 của `train_cnn.ipynb` về **`None`** (`EPOCHS = None`, `BATCH_SIZE = None`, `LEARNING_RATE = None`, `EARLY_STOPPING_PATIENCE = None`, `SEED = None`, `FILTERS = None`, `DROPOUT = None`, `USE_AMP = None`, `NUM_WORKERS = None`, `USE_SCHEDULER = None`, `WEIGHT_DECAY = None`), để `resolve_experiment_config()` tự động lấy baseline từ `configs/cnn.yaml` và chỉ ghi đè các biến khác `None`.
- **Kiểm chứng:** `test_yaml_single_source_of_truth_none_overrides` xác nhận mọi giá trị mặc định khớp đúng `configs/cnn.yaml` (`30, 64, 0.001, 7, [32, 64, 128], 0.3, 42, True, 4, False, 0.0`) và override cục bộ hoạt động độc lập.

---

## 4. Correct Experiment Tracking

- **Vấn đề & Nguyên nhân:** Trước đây `validation_metrics.json` lấy `training_time_sec` và `total_optimizer_steps` tại thời điểm `best_epoch` (chưa phản ánh chi phí tính toán của toàn bộ run nếu train thêm các epoch sau đó đến khi dừng/early stop), đồng thời `scan_completed_experiments()` tự gắn nhãn `"Completed"` hễ thấy `validation_metrics.json`.
- **Thay đổi thực hiện:**
  - `fit()` ghi nhận nguyên trạng các thông số tách biệt và lưu vào `run_summary.json`, `last_model.pth`, `metadata.json` và `validation_metrics.json`:
    - `best_epoch`, `epochs_completed`, `target_epochs`, `early_stopped`, `run_status` (`Running` → `Completed` / `Interrupted` / `Failed`).
    - `training_time_to_best_sec` và `total_training_time_sec` (ghi rõ `timing_scope`: gồm train + validation + checkpoint I/O, không gồm bước tính cache normalization).
    - `optimizer_steps_to_best`, `total_optimizer_steps` (số bước thực sự được `GradScaler` áp dụng), và `attempted_optimizer_steps` (tổng số lần gọi `scaler.step`, phát hiện các bước bị AMP skip khi `scaler.get_scale() < scale_before`).
  - `scan_completed_experiments()` phân biệt rõ `Completed`, `Interrupted`, `Failed`, `Running`, `Unknown (incomplete)` và `Not Run`; bảng so sánh trong notebook chỉ đề xuất winner từ các run `Completed`.
- **Kiểm chứng:** `test_experiment_tracking_statuses_and_comparison` xác nhận phân loại trung thực cả 4 trạng thái và giữ nguyên cả `to_best` lẫn `total` metrics.

---

## 5. Checkpoint & Resume Verification

- **Lỗi nghiêm trọng phát hiện khi kiểm tra thực tế trên CUDA (`PyTorch 2.15.0+cu132`):**
  - Khi lưu `rng_states` và nạp lại checkpoint với `map_location='cuda'`, `torch.load` tự động chuyển các RNG state tensor lên `cuda:0`. Khi gọi `torch.set_rng_state(...)` và `torch.cuda.set_rng_state_all(...)`, PyTorch ném lỗi **`TypeError: RNG state must be a torch.ByteTensor`** (vì API RNG của PyTorch yêu cầu CPU `uint8` `ByteTensor`!).
- **Thay đổi thực hiện:**
  - Chuẩn hóa `_to_cpu_uint8()` trong `capture_rng_states()`, `restore_rng_states()` và ngay trong `load_cnn_checkpoint(..., map_location=...)` để mọi RNG state tensor luôn nằm trên CPU `uint8`.
  - Tăng cường atomic save cho `save_cnn_checkpoint()` và `save_json_atomic()`: ghi vào file tạm có PID (`*.<pid>.tmp`), gọi `flush()` + `os.fsync()`, thực hiện `os.replace()` và dọn file tạm trong `finally` nếu bị ngắt giữa chừng.
- **Kiểm chứng:** `test_checkpoint_resume_roundtrip_and_cuda_rng_safety` thực thi trên GPU RTX 4060 (`map_location=cuda`): train nhiều batch với AMP + CosineAnnealingLR + EarlyStopping → save atomic → khởi tạo model/optimizer/scheduler/scaler mới → load với `map_location=cuda` → khôi phục toàn bộ states + RNG thành công không lỗi → thực hiện thêm 1 optimizer step và xác nhận `optimizer.state` tăng đúng +1 bước.
- **Giới hạn tái lập (Reproducibility):** Được ghi rõ trong notebook: dùng `num_workers > 0`, Data Augmentation hoặc `DETERMINISTIC_CUDNN = False` trên GPU không đảm bảo trùng khớp từng bit sau resume.

---

## 6. Evaluation Safety

- **Thay đổi thực hiện:**
  - Thêm `validate_execution_flags()` chặn ngay tại Cell 5 nếu bật đồng thời `RUN_TRAINING=True` và `RUN_TEST_EVALUATION=True`, hoặc bật `RESUME_TRAINING=True` thiếu `RUN_TRAINING=True` / `RESUME_RUN_ID`.
  - Thêm `validate_evaluation_checkpoint()` bắt buộc kiểm tra khớp `run_id`, `metadata.json`, `class_mapping`, `split_version` (`rugd_seq_split_v2`), và SHA-256 của manifest tương ứng với `dataset_variant` của checkpoint; notebook nạp lại dataset manifest, architecture và normalization trực tiếp từ checkpoint đã xác thực.
  - Thêm cờ `OVERWRITE_TEST_RESULTS = False`: nếu `test_metrics.json` hoặc `test_predictions.csv` đã tồn tại thì cảnh báo và bỏ qua không ghi đè.
- **Kiểm chứng:** `test_evaluation_safety_guards` kiểm tra toàn bộ các trường hợp xung đột cờ và sai lệch `run_id` / `manifest_sha256` đều raise `ValueError`.

---

## 7. Kết quả kiểm thử sau khi sửa lỗi & Trạng thái chưa xác minh

- `python -m compileall -q src tests`: **PASS**.
- `python -m unittest discover -s tests -v`: **PASS — Ran 20 tests, OK** (`test_cnn.py` [8 tests], `test_features.py` [5 tests], `test_smoke.py` [4 tests], `test_templates.py` [3 tests], gồm chạy tuần tự `train_cnn.ipynb` trong namespace mới từ cả repo root lẫn `src/training/`).
- `git diff --check`: **PASS**; `checkpoints/cnn/` và `results/{metrics,figures,predictions}/cnn/` vẫn chỉ có `.gitkeep`.
- **Chưa xác minh (ngoài phạm vi trước khi train chính thức):** Hội tụ thực tế 30 epochs của `EXP01`–`EXP04`, thống kê chuẩn hóa toàn bộ 79.392 ảnh (`data/processed/cnn_train_full_normalization_v2.json`), và đánh giá cuối trên tập Test.

---

## Phần B — Final Pre-Training Fixes (2026-12-03, Prompt 02.2)

### B.1. Checkpoint History & Timing Consistency (`fit()`)
- **Nguyên nhân:** Trong `fit()`, `save_cnn_checkpoint(...)` trước đây chạy trước `history_rows.append(row)` và trước khi cộng `ep_sec` vào `cumulative_train_sec`, khiến checkpoint tại epoch `N` chỉ chứa history đến epoch `N-1` và thời gian trong checkpoint lệch nhẹ so với `run_summary.json`.
- **Thay đổi:**
  - Cập nhật `cumulative_train_sec`, `total_applied_steps`, `epochs_completed`, `early_stopper`, `best_val_metrics` và `history_rows.append(row)` **trước** khi đóng gói `ckpt_payload` và ghi `best_model.pth` / `last_model.pth`.
  - Đồng bộ `timing_scope = "includes_train_and_validation_excludes_checkpoint_io_and_normalization_cache"` giữa `last_model.pth`, `best_model.pth` và `run_summary.json` (ghi rõ không bao gồm thao tác ghi file checkpoint hiện tại vì phải chốt giá trị trước khi serialize).
  - Khi `RESUME_TRAINING=True`, khôi phục cả `best_val_metrics` và `dataloader_generator_state` để không mất thông tin best checkpoint cũ hoặc trùng/mất epoch.
- **Kiểm chứng thực tế:** `test_fit_integration_checkpoint_history_and_resume_consistency` chạy trực tiếp hàm `fit()` trích từ `train_cnn.ipynb` (2 epochs → ngắt `KeyboardInterrupt` → resume train epoch 3): xác nhận sau gián đoạn `epoch == 2`, `len(history) == 2`, `cumulative_train_sec == total_training_time_sec`; sau resume có đủ `[1, 2, 3]` không trùng/thiếu trong cả `last_model.pth` lẫn `training_history.csv`.

### B.2. Fair Initialization & RNG Isolation Across `EXP01`–`EXP04`
- **Thay đổi:**
  - Bọc toàn bộ các cell khảo sát/preview/normalization (Cell 14, Cell 16, Cell 20) bằng `capture_rng_states()` / `restore_rng_states()`.
  - Gọi lại `seed_everything(...)` ngay trước khi khởi tạo `build_cnn(...)` ở Cell 22.
  - Thêm `make_dataloader_generator(seed)` và `seed_worker(worker_id)` trong `src/models/cnn_utils.py`, truyền vào `train_loader`, lưu `dataloader_generator_state` (CPU `uint8`) vào checkpoint và chuẩn hóa về CPU `uint8` trong `load_cnn_checkpoint()`.
- **Kiểm chứng thực tế:** `test_fair_initial_weights_across_exp01_to_exp04` xác minh toàn bộ tensor trọng số khởi tạo của `TerrainCNN` trùng khớp từng bit (`torch.equal`) giữa `EXP01`–`EXP04` bất kể cache hit/miss hay augmentation preview.

### B.3. Strengthened Resume Compatibility (Resume vs Tuning)
- **Thay đổi:** Mở rộng `validate_resume_compatibility(..., expected_run_id=..., allow_extend_epochs=...)` kiểm tra thêm `run_id`, `learning_rate`, `batch_size`, `optimizer`, `use_scheduler`, `weight_decay`, `use_amp`, `seed`, `early_stopping_patience`, `selection_metric`, `augmentation` config, `use_weighted_sampler`; từ chối resume các run đã `early_stopped` hoặc đã đạt `target_epochs`; thêm cờ `ALLOW_EXTEND_EPOCHS = False` ở Cell 6 (và chặn tăng epochs khi `use_scheduler=True` vì làm thay đổi `CosineAnnealingLR` `T_max`).
- **Kiểm chứng thực tế:** `test_strengthened_resume_compatibility_matrix` kiểm tra toàn bộ các trường hợp sai lệch hyperparameter/trạng thái đều raise `ValueError`.

### B.4. Kết quả kiểm thử cuối cùng (sau khi hoàn tất Prompt 02.2)
- `python -m compileall -q src tests`: **PASS**
- `python -m unittest discover -s tests -v`: **PASS — Ran 23 tests, OK** (`test_cnn.py` [11 tests], `test_features.py` [5 tests], `test_smoke.py` [4 tests], `test_templates.py` [3 tests], gồm chạy tuần tự `train_cnn.ipynb` và integration test `fit()`).
- `git diff --check`: **PASS**; `checkpoints/cnn/` và `results/{metrics,figures,predictions}/cnn/` sạch (chỉ chứa `.gitkeep`).

