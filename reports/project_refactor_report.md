# Project Review, Restructuring & Audit Report

> [!NOTE]
> **Cập nhật bổ sung (2026-12-03 — Dataset Re-Audit V2):** Sau báo cáo refactor này, dữ liệu đã được tổ chức lại thành `data/datasets/results_CNN/` và `data/datasets/results_ML/`, đồng thời file `features_hsv_lbp_hog_new_split.csv` đã được xác minh khớp 100% split `v2` với CNN và giải quyết hoàn toàn Data Leakage blocker. Xem [dataset_reaudit_v2.md](dataset_reaudit_v2.md).

**Ngày hoàn thiện:** 2026-12-03
**Branch hiện tại:** `main` (chưa commit/push theo quy tắc an toàn Git).
**Mục tiêu nhiệm vụ:** Review toàn bộ repository, kiểm tra dataset & nguy cơ Data Leakage, cập nhật kiến trúc, configurations, agent rules/skills và kiểm thử offline để sẵn sàng cho bước tiếp theo (`src/training/train_cnn.ipynb`).

---

## 1. Phân loại các thành phần hiện có trong repository

| Thành phần | Phân loại | Ghi chú |
| --- | --- | --- |
| `data/datasets/rugd_data/`, `features_hsv_lbp_hog-001.csv`, `results (1)/rugd_cnn_output/` | **Đã triển khai & Tái sử dụng** | 136.060 RGB patches 64×64, CSV 1.822-d và CNN Full/Reduced manifests đều hợp lệ và giữ nguyên vẹn |
| `src/features/*`, `configs/features.yaml`, `tests/test_features.py`, `reports/feature_dataset_audit.md` | **Đã triển khai & Tái sử dụng** | Giữ nguyên không chỉnh sửa; đạt 15/15 equivalence mẫu |
| `src/preprocessing/RUGD_Tuan1_Colab.ipynb`, `RUGD_Chuan_bi_KNN.ipynb` | **Đã triển khai (Notebook nguồn của Dũng)** | Giữ nguyên; `RUGD_Chuan_bi_KNN.ipynb` giải thích nguồn gốc tái chia `v2` và nhúng `rugd_features.py` |
| `AGENTS.md`, `README.md`, `requirements.txt`, `.gitignore`, 7 skills cũ | **Đã có & Đã cập nhật** | Đồng bộ với kế hoạch mới (Ensemble, Realtime, Isaac Sim, notebook-first, rule split `v2`) |
| `configs/{dataset,cnn,knn,svm,random_forest}.yaml`, `tests/{test_smoke,test_templates}.py` | **Đã có & Đã cập nhật** | Mở rộng schema hợp đồng 9 YAML, 10 skills, 14 template notebooks |
| `src/{preprocessing,models,evaluation,inference}/*.py` cũ & 12 template notebooks cũ | **Template / Placeholder (Giữ nguyên)** | Giữ nguyên trạng thái scaffold để bảo toàn công việc thành viên |
| `src/backend/README.md`, `frontend/README.md`, `.vscode/settings.json` | **Reserved / Giữ nguyên** | Không mở rộng ứng dụng web/API ở giai đoạn này |
| `src/models/ensemble.py`, `src/inference/{patch_predictor,realtime_predictor}.py`, `src/simulation/*`, `train_ensemble.ipynb`, `infer_ensemble.ipynb`, `configs/{ensemble,inference,simulation}.yaml`, 3 skills mới, 3 reports mới | **Mới tạo (Scaffold / Docs)** | Phục vụ Ensemble, Realtime Inference, Isaac Sim và tài liệu kiến trúc/audit |
| `src/features/dataset_features.py` (dòng 94 kiểm tra thư mục split) | **Nguy cơ xung đột với `v2`** | Khi convert `features_hsv_lbp_hog-001.csv` sang `v2`, logic check `rel.parts[1] == row.split` sẽ xung đột do 41.713 dòng có tên thư mục cũ |

---

## 2. Cấu trúc cây thư mục trước và sau cập nhật

### Trước cập nhật (tóm tắt các vùng thay đổi)
- `.agents/skills/`: 7 skills (`project-bootstrap`, `rugd-data-pipeline`, `terrain-feature-engineering`, `traditional-ml-experiments`, `cnn-training`, `model-evaluation`, `model-inference`).
- `configs/`: 6 YAML (`dataset`, `features`, `knn`, `svm`, `random_forest`, `cnn`).
- `checkpoints/`: `cnn/`, `knn/`, `random_forest/`, `svm/`.
- `results/metrics/`: `cnn/`, `features/`, `knn/`, `random_forest/`, `svm/`.
- `src/`: thiếu `ensemble.py`, `train_ensemble.ipynb`, `infer_ensemble.ipynb`, `patch_predictor.py`, `realtime_predictor.py`, và gói `src/simulation/`.
- `reports/`: `feature_dataset_audit.md`.

### Sau cập nhật
- `.agents/skills/`: **10 skills** (bổ sung `ensemble-learning`, `realtime-inference`, `isaac-sim-integration`).
- `configs/`: **9 YAML** (bổ sung `ensemble.yaml`, `inference.yaml`, `simulation.yaml`; cập nhật `dataset.yaml`, `cnn.yaml`, `knn.yaml`, `svm.yaml`, `random_forest.yaml`).
- `checkpoints/`: bổ sung `ensemble/.gitkeep`.
- `results/metrics/`: bổ sung `ensemble/.gitkeep`, `simulation/.gitkeep`.
- `src/models/`: bổ sung `ensemble.py`.
- `src/training/`: bổ sung `train_ensemble.ipynb`.
- `src/inference/`: bổ sung `patch_predictor.py`, `realtime_predictor.py`, `infer_ensemble.ipynb`.
- `src/simulation/`: mới tạo `README.md`, `__init__.py`, `camera_interface.py`, `terrain_classifier.py`, `robot_demo.py`.
- `reports/`: bổ sung `architecture.md`, `dataset_compatibility_audit.md`, `project_refactor_report.md`.

---

## 3. Danh sách file tạo mới, chỉnh sửa và giữ nguyên

### File tạo mới
- `.agents/skills/ensemble-learning/SKILL.md`
- `.agents/skills/realtime-inference/SKILL.md`
- `.agents/skills/isaac-sim-integration/SKILL.md`
- `configs/ensemble.yaml`, `configs/inference.yaml`, `configs/simulation.yaml`
- `checkpoints/ensemble/.gitkeep`, `results/metrics/ensemble/.gitkeep`, `results/metrics/simulation/.gitkeep`
- `src/models/ensemble.py`
- `src/training/train_ensemble.ipynb`
- `src/inference/infer_ensemble.ipynb`, `src/inference/patch_predictor.py`, `src/inference/realtime_predictor.py`
- `src/simulation/__init__.py`, `src/simulation/README.md`, `src/simulation/camera_interface.py`, `src/simulation/terrain_classifier.py`, `src/simulation/robot_demo.py`
- `reports/architecture.md`, `reports/dataset_compatibility_audit.md`, `reports/project_refactor_report.md`

### File chỉnh sửa trong đợt refactor này
- `AGENTS.md`
- `README.md`
- `requirements.txt`
- `.gitignore`
- `configs/dataset.yaml`, `configs/cnn.yaml`, `configs/knn.yaml`, `configs/svm.yaml`, `configs/random_forest.yaml`
- `.agents/skills/{project-bootstrap,rugd-data-pipeline,terrain-feature-engineering,traditional-ml-experiments,cnn-training,model-evaluation,model-inference}/SKILL.md`
- `tests/test_smoke.py`, `tests/test_templates.py`

### File giữ nguyên (không đụng tới dữ liệu hay công việc thành viên)
- Toàn bộ `data/datasets/` (bao gồm `rugd_data/`, `features_hsv_lbp_hog-001.csv`, `results (1)/rugd_cnn_output/`).
- Toàn bộ `src/features/` (`color_histogram.py`, `lbp.py`, `hog.py`, `feature_extractor.py`, `dataset_features.py`), `configs/features.yaml`, `tests/test_features.py`.
- Toàn bộ `reports/feature_dataset_audit.md`, `results/metrics/features/csv-audit-001/audit.json`.
- Toàn bộ các notebook sẵn có: `src/preprocessing/RUGD_Tuan1_Colab.ipynb`, `src/preprocessing/RUGD_Chuan_bi_KNN.ipynb`, `src/training/train_{knn,svm,random_forest,cnn}.ipynb`, `src/inference/infer_{knn,svm,random_forest,cnn}.ipynb`, `src/evaluation/compare_models.ipynb`, `experiments/*.ipynb`.
- Toàn bộ scaffold Python sẵn có trong `src/preprocessing/*.py`, `src/models/{knn,svm,random_forest,cnn}.py`, `src/evaluation/*.py`, `src/inference/{model_loader,predictor}.py`.
- `src/backend/README.md`, `frontend/README.md`, `.vscode/settings.json`.

---

## 4. Quyết định kiến trúc & Cơ chế phát hiện Skill của Antigravity

1. **Skill Discovery của Antigravity:** Đã kiểm tra tài liệu `agy-customizations`: Antigravity tự động quét từ thư mục làm việc hiện tại lên repository root theo đường dẫn `.agents/skills/*/SKILL.md` (cũng như `.agent/`, `_agents/`, `_agent/`). Như vậy toàn bộ **10 skills** tại `.agents/skills/` được cả Antigravity và các coding agent tương thích `AGENTS.md` tự động nhận diện mà không cần cấu hình riêng.
2. **Configuration-Driven & Single Source of Truth:** `configs/dataset.yaml` làm nguồn chung cho 5 lớp, canonical `class_mapping`, seed 42, đường dẫn tương đối (hỗ trợ `"data/datasets/results (1)/rugd_cnn_output"`), và `rugd_seq_split_v2`. `configs/cnn.yaml` đồng bộ đúng cấu hình baseline để `train_cnn.ipynb` đọc trực tiếp.
3. **Notebook-First Training:** Toàn bộ training nằm trong `src/training/train_*.ipynb`, không tạo `train_*.py` thay thế; logic tái sử dụng nằm trong `src/` dưới dạng module import-safe.
4. **Standardized Patch Interface (`src/inference/patch_predictor.py`):** Mọi predictor nhận 64×64 RGB uint8 và trả `PredictionResult` (`predicted_class`, `predicted_class_index`, `confidence`, `probabilities`) để ghép nối sạch sẽ sang Ensemble, Realtime Inference và Isaac Sim.
5. **Tách biệt môi trường Isaac Sim:** Không cài hoặc trộn Isaac Sim vào `ML-terrain` hay `requirements.txt`.

---

## 5. Kiểm tra môi trường thực tế

- **OS:** `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- **Conda Environment:** `ML-terrain` (`/home/choconadyne/miniconda3/envs/ML-terrain/bin/python`)
- **Python:** `3.11.18`
- **GPU / CUDA:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`torch 2.15.0+cu132`, `torchvision 0.29.2+cu132`, `torch.cuda.is_available() == True`, CUDA `13.2`).
- **Thư viện chính đã cài:** `numpy 2.4.6`, `pandas 2.3.3`, `scipy 1.17.1`, `cv2 4.14.0`, `PIL 12.3.0`, `skimage 0.26.0`, `sklearn 1.9.1`, `joblib 1.6.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `tensorboard 2.21.0`, `tqdm 4.70.1`, `yaml 6.0.4`, `nbformat 5.11.1`, `ipykernel 7.4.0`, `jupyterlab 4.6.6`.

---

## 6. Tóm tắt kiểm tra Dataset & Data Leakage

Chi tiết đầy đủ xem tại [dataset_compatibility_audit.md](dataset_compatibility_audit.md):
- **Tương thích vật lý:** `rugd_data/manifest.csv`, `features_hsv_lbp_hog-001.csv` và `manifest_full.csv` khớp 100% tập **136.060** `patch_path` (0 file thiếu trên đĩa, 0 sai lệch nhãn/tọa độ/purity).
- **CNN Full vs Reduced:** `manifest_reduced.csv` (34.138 train) là tập con của `manifest_full.csv` (79.392 train) với `caps={grass: 15000, gravel: 8000}`, `per_frame_cap=8`, `seed=42`, dùng **chính xác cùng Val (26.350) và Test (30.318)**.
- **Quy tắc đọc split CNN:** Có **41.713 / 136.060** dòng trong `manifest_full.csv` có tên thư mục trong `patch_path` khác với cột `split` mới → **bắt buộc dùng Custom Dataset đọc cột `split`**, cấm `ImageFolder`/`random_split`.
- **BLOCKER Data Leakage:** `features_hsv_lbp_hog-001.csv` đang mang split cũ `v1`, khác 3 sequence (`creek`, `trail-3`, `trail-4`) so với split mới `v2` của CNN → gây rò rỉ **11.887 patch** từ `v1_train` vào `v2_test` (98,8% `asphalt` ở Test) và làm giao `v1_val ∩ v2_val` mất hoàn toàn lớp `rock`.

---

## 7. Kết quả kiểm thử thực tế

- **Trước refactor:** `unittest discover -s tests -v` thất bại **3/11 tests** tại `test_templates.py` do chưa xử lý `src/preprocessing/RUGD_Chuan_bi_KNN.ipynb` (đòi file Colab `/content/features_hsv_lbp_hog.csv` và làm tổng số notebook vượt 12).
- **Sau refactor (chạy với `/home/choconadyne/miniconda3/envs/ML-terrain/bin/python`):**
  - `python -m compileall -q src tests`: **PASS** (exit code 0).
  - `python -m unittest discover -s tests -v`: **PASS — Ran 11 tests, OK** (`test_features.py` [4 tests], `test_smoke.py` [4 tests], `test_templates.py` [3 tests], gồm cả format validation cho `RUGD_Tuan1_Colab.ipynb` & `RUGD_Chuan_bi_KNN.ipynb` và sequential execution cho toàn bộ 14 template notebooks).
  - Kiểm tra toàn bộ đường dẫn trong `configs/dataset.yaml`: **16/16 paths `exists=True`**.
  - Kiểm tra liên kết Markdown trong `README.md`, `AGENTS.md`, `reports/architecture.md`, `reports/dataset_compatibility_audit.md`: **0 broken links**.
  - `git diff --check`: **PASS** (không có lỗi whitespace).

---

## 8. Blockers & Các đề xuất cần nhóm xác nhận

1. **[BLOCKER — Cần nhóm xác nhận ngay]:** Thống nhất áp dụng **`rugd_seq_split_v2` (`sequence_splits_new.csv`)** làm split chuẩn duy nhất cho cả **Traditional ML (KNN/SVM/RF)** và **CNN**, bằng cách map lại cột `split` theo `sequence`/`patch_path` từ `features_hsv_lbp_hog-001.csv` (không tính lại 1.822 đặc trưng).
2. **Xác nhận `class_mapping` chung:** `asphalt: 0, dirt: 1, grass: 2, gravel: 3, rock: 4` trong `configs/dataset.yaml` (hoặc xác nhận lại nếu thành viên dùng thứ tự khác, miễn luôn đồng bộ và align theo tên lớp khi Ensemble).
3. **Cập nhật `src/features/dataset_features.py` (khi làm task Traditional ML):** Cập nhật kiểm tra thư mục split ở dòng 94 để tương thích khi export/convert dữ liệu theo split `v2`.
4. **Phân công chi tiết giai đoạn sau & Isaac Sim:** Xác nhận phiên bản NVIDIA Isaac Sim và robot USD asset trên máy Phúc trước khi viết code `src/simulation/`.

---

## 9. Hướng dẫn bước tiếp theo cho Huy (`src/training/train_cnn.ipynb`)

Repository đã sẵn sàng để bạn bắt đầu triển khai **Custom CNN**:
1. Chuyển sang branch nhiệm vụ riêng (ví dụ `git switch -c feat/cnn` sau khi review & xử lý các thay đổi hiện tại).
2. Chọn kernel conda **`ML-terrain`** (Python 3.11.18, PyTorch `2.15.0+cu132`, RTX 4060).
3. Cài đặt Custom PyTorch CNN và Custom `Dataset` trong `src/models/cnn.py`, đọc đường dẫn từ `configs/dataset.yaml` và hyperparameter từ `configs/cnn.yaml` (`filters: [32, 64, 128]`, `dropout: 0.3`, `epochs: 30`, `batch_size: 64`, `lr: 0.001`, `selection_metric: macro_f1`).
4. Đảm bảo `Dataset` đọc trực tiếp cột `split` của `manifest_full.csv` / `manifest_reduced.csv` (không dùng `ImageFolder`), chỉ augment trên `train`, ghi lại exact normalization stats, lưu checkpoint thật vào `checkpoints/cnn/<experiment_id>/model.pth` + `metadata.json`, và chỉ đánh giá Test một lần sau khi chốt cấu hình trên Validation.
