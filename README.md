# Phân loại địa hình cho robot sử dụng Machine Learning, Deep Learning và Ensemble Learning trên môi trường mô phỏng NVIDIA Isaac Sim

Dự án cuối kỳ môn **Học máy ứng dụng** (nhóm 3 sinh viên), xây dựng hệ thống nhận diện **5 lớp địa hình** (`grass`, `dirt`, `gravel`, `rock`, `asphalt`) theo **patch ảnh RGB 64×64** từ bộ dữ liệu [RUGD](http://rugd.vision/), kết hợp 4 mô hình có giám sát (**KNN, SVM, Random Forest, Custom CNN**), **Ensemble Learning**, **Realtime Inference** và tích hợp camera robot trên **NVIDIA Isaac Sim**.

> [!IMPORTANT]
> **Phạm vi hiện tại:** Dự án thực hiện **patch-level terrain classification** (phân loại trên các ô/patch 64×64), **không phải** pixel-level semantic segmentation. Giai đoạn hiện tại **không** triển khai Reinforcement Learning, SLAM, autonomous navigation hay robot path planning.

---

## 1. Mục tiêu dự án

1. Xây dựng, huấn luyện và tinh chỉnh 4 mô hình phân loại địa hình thành phần: **K-Nearest Neighbors (KNN)**, **Support Vector Machine (SVM)**, **Random Forest (RF)** và **Custom Convolutional Neural Network (CNN)**.
2. Đánh giá và so sánh công bằng các mô hình trên cùng tập đánh giá không rò rỉ dữ liệu (Data Leakage).
3. Nghiên cứu **Ensemble Learning** kết hợp dự đoán từ các mô hình thành phần (chỉ chốt phương pháp kết hợp sau khi có kết quả thực nghiệm trên Validation).
4. Xây dựng pipeline **inference ảnh tĩnh** và **realtime inference** từ video/camera với chuẩn giao tiếp thống nhất.
5. Tích hợp mô hình vào **NVIDIA Isaac Sim** để demo nhận diện địa hình từ camera của robot mô phỏng và đo tốc độ xử lý (latency / FPS).

---

## 2. Thành viên và phân công

| Thành viên | Vai trò & Phụ trách chính |
| --- | --- |
| **Uông Gia Huy** *(Team Leader)* | Quản lý kiến trúc và tiến độ dự án; xây dựng **Custom CNN** (`src/models/cnn.py`, `src/training/train_cnn.ipynb`, `src/inference/infer_cnn.ipynb`); training, validation, evaluation và hyperparameter tuning CNN; phối hợp xây dựng Ensemble và tích hợp hệ thống. |
| **Bùi Mạnh Dũng** | Data preprocessing; patch extraction; data sampling; hand-crafted feature extraction (HSV, LBP, HOG); xây dựng, training và tuning **KNN** (`src/models/knn.py`, `src/training/train_knn.ipynb`, `src/inference/infer_knn.ipynb`). |
| **Đinh Văn Phúc** | Xây dựng, training và tuning **SVM** (`src/models/svm.py`, `train_svm.ipynb`, `infer_svm.ipynb`) và **Random Forest** (`src/models/random_forest.py`, `train_random_forest.ipynb`, `infer_random_forest.ipynb`); chuẩn bị môi trường **NVIDIA Isaac Sim**. |

> **Lưu ý phối hợp:** **Ensemble Learning**, **Realtime Inference** và **tích hợp NVIDIA Isaac Sim** là các hạng mục phối hợp chung giữa các thành viên; phân công chi tiết sẽ được nhóm thống nhất sau khi hoàn thành 4 mô hình thành phần.

---

## 3. Pipeline tổng thể

```mermaid
flowchart LR
    A["RUGD 64×64 RGB Patches<br/>(data/datasets/rugd_data/)"] --> B["Nhánh Traditional ML<br/>features_hsv_lbp_hog_new_split.csv (1822-d, v2)"]
    A --> C["Nhánh Custom CNN<br/>results_CNN/rugd_cnn_output/manifest_{full,reduced}.csv"]
    B --> D["KNN / SVM / Random Forest<br/>(src/training/train_*.ipynb)"]
    C --> E["Custom PyTorch CNN<br/>(src/training/train_cnn.ipynb)"]
    D --> F["Shared Patch Interface<br/>& Validation Evaluation"]
    E --> F
    F --> G["Ensemble Learning<br/>(src/training/train_ensemble.ipynb)"]
    F --> H["Static & Realtime Inference<br/>(src/inference/realtime_predictor.py)"]
    G --> H
    H --> I["NVIDIA Isaac Sim Robot Demo<br/>(src/simulation/)"]
```

---

## 4. Dataset và hai nhánh dữ liệu

### 4.1. Dataset chính thức: `rugd_hard_surface_v1` (từ 2026-12-10)
- Thư mục `data/rugd_hard_surface_data/` (không commit, đã ignore): `patches/`, `manifest.csv`, `features.npz`, `sequence_splits_new.csv`, `patch_counts.csv`.
- **173.180 patch RGB 64×64**, purity ≥ 0.80, 18 sequence, split theo sequence `rugd_seq_split_v2`, `seed = 42`.
- **4 lớp** (mapping trong `configs/dataset.yaml`): `grass=0`, `gravel=1`, `hard_surface=2` (gộp RUGD `asphalt` + `concrete`, cột `original_label` giữ nhãn gốc), `mulch=3`. Hai lớp `dirt`, `rock` của bộ cũ bị bỏ vì quá ít mẫu ở Val/Test.

| Lớp | Train | Val | Test |
|---|---:|---:|---:|
| grass | 54.917 | 20.463 | 19.719 |
| gravel | 12.734 | 4.080 | 9.010 |
| hard_surface | 5.187 | 1.864 | 1.364 |
| mulch | 29.593 | 6.533 | 7.716 |
| **Tổng** | **102.431** | **32.940** | **37.809** |

- **Quy tắc bất biến:** Không tải lại RUGD, không chạy lại patch extraction, không xóa/di chuyển/sao chép hàng loạt patch, không đổi kích thước hay nhãn patch.
- Bộ 5 lớp cũ (`asphalt, dirt, grass, gravel, rock` trong `data/datasets/`, cấu hình ở `dataset.yaml:legacy_5class`) chỉ để tham khảo; **không trộn** số liệu hai bộ với nhau. Kết quả CNN EXP01–04 đã commit trong `results/` là của bộ cũ.

### 4.2. Nhánh Traditional ML (KNN, SVM, Random Forest)
- Dùng `data/rugd_hard_surface_data/features.npz`: `X` (173.180 × **1.822** đặc trưng thô float32 = 48 HSV + 10 LBP + 1.764 HOG), `labels`, `original_labels`, `split`, `feature_names`; thứ tự dòng trùng `manifest.csv`.
- Đã kiểm tra: đặc trưng tính lại bằng `src/features/FeatureExtractor` trên patch mẫu trùng khớp tuyệt đối với `features.npz`.
- Đọc qua `src/training/feature_table.load_variant`, chọn bằng `data_variant` trong `configs/{knn,svm,random_forest}.yaml`.
- Chỉ fit `StandardScaler` hoặc các phép biến đổi học tham số trên **Train** bên trong `sklearn.pipeline.Pipeline`.

### 4.3. Nhánh Custom CNN
- CNN nhận trực tiếp ảnh RGB 64×64 qua Custom PyTorch `Dataset`, đọc `data/rugd_hard_surface_data/manifest.csv` (biến thể **Full**).
- **Reduced chưa có** cho bộ dữ liệu mới (`cnn_variants.reduced.manifest: null`), nên hiện chỉ chạy được **EXP01**; EXP02–EXP04 cần một manifest undersampling chỉ trên Train, giữ nguyên Val/Test.
- **Bắt buộc:** đọc cột `split` trong manifest làm nguồn chân lý; không dùng `ImageFolder`/`random_split`.

### 4.4. Kiểm tra Data Leakage (`rugd_hard_surface_v1`, 2026-12-10)
- 0 sequence và 0 cặp `(sequence, frame)` nằm ở nhiều split; 0 `patch_path` trùng; split trong manifest khớp `sequence_splits_new.csv`; tên thư mục trong `patch_path` khớp cột `split` ở mọi dòng.
- `features.npz` khớp 1–1 với `manifest.csv` (nhãn và split); không có NaN/inf.
- Sequence: Train = creek, park-1, park-2, trail, trail-5, trail-7, trail-10, trail-12…15; Val = park-8, trail-4, village; Test = trail-3, trail-6, trail-9, trail-11.
- Các báo cáo `reports/dataset_reaudit_v2.md`, `reports/dataset_compatibility_audit.md` mô tả bộ 5 lớp cũ.

---

## 5. Ensemble Learning, Realtime Inference và NVIDIA Isaac Sim

- **Ensemble Learning (`src/models/ensemble.py`, `configs/ensemble.yaml`, `train_ensemble.ipynb`, `infer_ensemble.ipynb`):**
  - Chuẩn hóa đầu ra các mô hình về định dạng chung (`PredictionResult`: `predicted_class`, `predicted_class_index`, `confidence`, `probabilities`).
  - Align vector xác suất theo **tên lớp** (không giả định index nội bộ sklearn và PyTorch trùng nhau).
  - Kiểm tra/hiệu chỉnh xác suất (đặc biệt với **SVM**) trước khi thử Soft Voting / Weighted Soft Voting.
  - Chọn phương pháp và tối ưu trọng số **chỉ trên tập Validation chung**; không mặc định Ensemble luôn tốt hơn CNN.
- **Realtime Inference (`src/inference/patch_predictor.py`, `src/inference/realtime_predictor.py`, `configs/inference.yaml`):**
  - Pipeline: `Camera/Video Frame (RGB) -> Optional ROI -> Cắt patch 64×64 -> Batch Inference -> Overlay & FPS`.
  - Hỗ trợ đo latency từng công đoạn và FPS thực tế.
- **NVIDIA Isaac Sim (`src/simulation/`, `configs/simulation.yaml`):**
  - Giai đoạn `Planned / Scaffold`. Bắt buộc kiểm tra phiên bản Isaac Sim thực tế và **tách riêng môi trường Python** nếu thư viện xung đột với `ML-terrain` trước khi viết code API simulator.

---

## 6. Cấu trúc thư mục

```text
terrain-classification/
├── AGENTS.md                       # Quy tắc điều phối chung và routing tới 10 skills
├── README.md                       # Tài liệu tổng quan dự án
├── requirements.txt                # Dependencies phân nhóm (không chứa Isaac Sim)
├── .gitignore
├── .agents/skills/                 # 10 agent skills (7 cập nhật + 3 mới)
├── configs/                        # 9 file YAML (dataset, features, 4 model, ensemble, inference, simulation)
├── data/
│   ├── raw/, processed/, splits/
│   └── datasets/                   # rugd_data/, results_ML/, results_CNN/ (và legacy features v1)
├── checkpoints/
│   ├── knn/, svm/, random_forest/, cnn/, ensemble/
├── experiments/                    # data_analysis.ipynb, feature_analysis.ipynb, kmeans_clustering.ipynb
├── src/
│   ├── preprocessing/              # dataset.py, split_dataset.py, patch_extraction.py (+ notebook gốc của Dũng)
│   ├── features/                   # color_histogram.py, lbp.py, hog.py, feature_extractor.py, dataset_features.py
│   ├── models/                     # knn.py, svm.py, random_forest.py, cnn.py, ensemble.py
│   ├── training/                   # train_{knn,svm,random_forest,cnn,ensemble}.ipynb
│   ├── evaluation/                 # metrics.py, visualization.py, compare_models.ipynb
│   ├── inference/                  # model_loader.py, predictor.py, patch_predictor.py, realtime_predictor.py, infer_*.ipynb
│   ├── simulation/                 # README.md, camera_interface.py, terrain_classifier.py, robot_demo.py
│   └── backend/README.md           # Reserved for future development
├── frontend/README.md              # Reserved for future development
├── results/
│   ├── metrics/{knn,svm,random_forest,cnn,ensemble,simulation}/
│   ├── figures/
│   └── predictions/
├── reports/
│   ├── architecture.md
│   ├── dataset_compatibility_audit.md
│   ├── dataset_reaudit_v2.md
│   ├── feature_dataset_audit.md
│   └── project_refactor_report.md
└── tests/                          # test_smoke.py, test_templates.py, test_features.py
```

---

## 7. Môi trường và Dependencies

Môi trường kiểm thử thực tế trên máy làm việc:
- **Conda environment:** `ML-terrain` (Python **3.11.18**).
- **GPU / CUDA:** NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch `2.15.0+cu132` (`torch.cuda.is_available() == True`).
- **Phân nhóm trong `requirements.txt`:** Core (`numpy`, `pandas`, `scipy`, `PyYAML`, `tqdm`), Image & Feature (`opencv-python`, `Pillow`, `scikit-image`), Traditional ML (`scikit-learn`, `joblib`), Deep Learning (`torch`, `torchvision`), Visualization & Tracking (`matplotlib`, `seaborn`, `tensorboard`), Notebook (`ipykernel`, `jupyterlab`).
- **Isaac Sim:** Không đưa dependency của Isaac Sim vào `requirements.txt` chung để tránh xung đột môi trường training.

```bash
conda activate ML-terrain
python --version
# Nếu tạo môi trường mới:
# python -m pip install -r requirements.txt
# python -m ipykernel install --user --name terrain-classification --display-name "Terrain Classification (Python 3.11)"
```

---

## 8. Quy chuẩn Notebook, Config, Checkpoint và Experiment

### 8.1. Notebook-First Training Policy
- **Bắt buộc** thực hiện toàn bộ training và tuning trong `src/training/train_<model>.ipynb` (không tạo `train_cnn.py`, `train_knn.py`, `train_svm.py`, `train_random_forest.py` thay thế notebook).
- Chạy local Jupyter / VS Code Notebook (không phụ thuộc Google Colab), có thể kích hoạt CUDA trên máy cá nhân.
- Giải thích bằng **Markdown tiếng Việt**, tên biến/hàm bằng **tiếng Anh**, hỗ trợ **Restart Kernel and Run All** tuần tự từ trên xuống.
- Mỗi notebook training đọc một nguồn cấu hình tập trung từ `configs/<model>.yaml` + `configs/dataset.yaml`, không tạo hai bộ hyperparameter mâu thuẫn nhau.

### 8.2. Checkpoint & Experiment Tracking
- Checkpoint lưu độc quyền (`exist_ok=False`) tại `checkpoints/<model>/<experiment_id>/`:
  - Traditional ML: `model.joblib` (full fitted `Pipeline`) + `metadata.json`.
  - Custom CNN: `model.pth` (`state_dict`) + `metadata.json` (ghi rõ architecture, normalization mean/std, dataset variant, split ID).
  - Ensemble: `ensemble_config.json` + `metadata.json`.
- Kết quả thực nghiệm lưu tại `results/metrics/<model>/<experiment_id>/`, `results/figures/<experiment_id>/`, `results/predictions/<experiment_id>/`.
- Không ghi đè run cũ và không tạo checkpoint hoặc số đo giả.

### 8.3. Chuẩn giao tiếp giữa các mô hình
Đầu vào chuẩn là RGB patch `uint8 (64, 64, 3)`. Đầu ra chuẩn từ `BasePatchPredictor` (`src/inference/patch_predictor.py`):

```python
{
    "predicted_class": "grass",
    "predicted_class_index": 2,
    "confidence": 0.85,
    "probabilities": {
        "asphalt": 0.02,
        "dirt": 0.03,
        "grass": 0.85,
        "gravel": 0.06,
        "rock": 0.04,
    },
}
```
*(Đây chỉ là ví dụ cấu trúc giao tiếp, không phải kết quả dự đoán thực tế).*

---

## 9. Roadmap & Trạng thái triển khai hiện tại

| Hạng mục | Trạng thái | Ghi chú |
| --- | --- | --- |
| RUGD 64×64 Patch Dataset (`rugd_data/`) | **Implemented** | 136.060 patch PNG, 18 sequences, 0 file thiếu |
| Feature Extraction HSV+LBP+HOG (`src/features/`, CSV 1.822-d) | **Implemented** | Đã audit CSV & equivalence 15/15 patch mẫu |
| CNN Manifests Full & Reduced (`rugd_cnn_output/`) | **Implemented** | Đã xác minh Full=79.392 train, Reduced=34.138 train |
| Repository Architecture, 9 YAML Configs, 10 Skills, Reports | **Implemented** | Hoàn tất refactor kiến trúc mới |
| Thống nhất Sequence Split `v2` cho Traditional ML | **Implemented** | Đã xác minh `features_hsv_lbp_hog_new_split.csv` (0 Data Leakage, chung Val/Test với CNN) |
| Custom CNN Training (`src/models/cnn.py`, `train_cnn.ipynb`) | **In Progress (Next)** | `configs/cnn.yaml` & cấu trúc đã sẵn sàng để Huy triển khai |
| KNN, SVM, Random Forest Training & Tuning | **Planned** | Hiện có template notebook và scaffold module |
| Model Evaluation & Comparison (`compare_models.ipynb`) | **Planned** | Đợi các mô hình thành phần train xong trên `v2` |
| Ensemble Learning (`train_ensemble.ipynb`, `ensemble.py`) | **Planned** | Đợi 4 mô hình thành phần + hiệu chỉnh xác suất |
| Static & Realtime Inference (`patch_predictor.py`, `realtime_predictor.py`) | **Planned** | Đã có interface contract và scaffold |
| NVIDIA Isaac Sim Integration (`src/simulation/`) | **Planned** | Chưa kiểm tra phiên bản Isaac Sim & robot USD asset |

---

## 10. HSV + LBP + HOG và tái sử dụng CSV của Dũng

Đọc báo cáo thực tế tại [reports/feature_dataset_audit.md](reports/feature_dataset_audit.md).
Không chạy lại preprocessing, không tải RUGD và không chia lại dataset.
Các lệnh dưới đây chạy từ root repository trong môi trường `ML-terrain`.

- `src/features/color_histogram.py`: Pillow HSV, histogram 16 bins/kênh,
  range `[0,256)`, chuẩn hóa từng kênh; 48 chiều theo H, S, V.
- `src/features/lbp.py`: Pillow L uint8, uniform P=8/R=1, bỏ viền 1 pixel,
  histogram 10 bins chuẩn hóa; tái sử dụng công thức trong cell 12 notebook Dũng.
- `src/features/hog.py`: Pillow L, 9 orientations, cell 8×8, block 2×2,
  L2-Hys, `transform_sqrt=False`, 1764 chiều (đã trùng khớp với `rugd_features.py` nhúng trong `RUGD_Chuan_bi_KNN.ipynb`).
- `src/features/feature_extractor.py`: đọc ảnh một lần, kiểm tra RGB uint8
  64×64×3, ghép HSV → LBP → HOG, trả float32 (1822,). Không resize ngầm.
- `src/features/dataset_features.py`: audit theo chunks, kiểm tra manifest/split (hỗ trợ logical `v2` split khác tên thư mục vật lý),
  so sánh số học theo từng nhóm, chuyển CSV trực tiếp sang NPY hoặc trích xuất
  theo manifest.

```python
from pathlib import Path
import numpy as np
from src.features.feature_extractor import FeatureExtractor

extractor = FeatureExtractor()
# rgb: numpy array uint8 (64, 64, 3); frame OpenCV phải đổi BGR sang RGB trước.
vector = extractor.extract(rgb)
vector_from_file = extractor.extract_from_path(Path("path/to/patch.png"))
batch = extractor.extract_batch([rgb])  # batch nhỏ trong RAM
names = extractor.get_feature_names()
```

```bash
conda activate ML-terrain
python -m src.features.feature_extractor --mode audit \
  --csv data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv \
  --dataset-dir data/datasets/rugd_data --chunk-size 1024 \
  --samples-per-group 1 --report reports/my_feature_audit.json
```

### 10.1. SVM và Random Forest (Phúc)

`src/training/train_svm.ipynb` và `train_random_forest.ipynb` đọc biến thể dữ liệu
chọn bởi `data_variant` trong `configs/{svm,random_forest}.yaml`, khai báo ở
`dataset.yaml:traditional_ml_variants`:

- `hard_surface_v1` (mặc định, bộ chính thức): `features.npz` + `manifest.csv`, 4 lớp.
- `legacy_5class`: CSV 5 lớp cũ, chỉ để tham khảo; không so sánh trực tiếp với bộ 4 lớp.
Quy trình: tune trên tập con train phân tầng (`tuning_train_samples`), chọn theo
validation Macro-F1, refit (`final_train_samples`), đánh giá test đúng một lần,
lưu `checkpoints/<model>/<run_id>/model.joblib` + `metadata.json`. Đặt
`TERRAIN_SCAFFOLD_ONLY=1` để chỉ chạy phần setup.

```bash
conda activate ml
python -m ipykernel install --user --name ml --display-name "Python (ml)"
jupyter lab src/training/train_svm.ipynb
```

---

## 11. Kiểm tra offline và quy tắc Git

```bash
conda activate ML-terrain
python -m compileall -q src tests
python -m unittest discover -s tests -v
git diff --check
git status --short
```

- Làm việc trên branch theo nhiệm vụ (`feat/cnn`, `feat/knn`, `feat/svm`, `feat/random-forest`, `feat/evaluation`, ...), không `git reset --hard`, không `git clean`, không force push, không commit dữ liệu ảnh/CSV lớn/weights/video/USD.
- Tham khảo thêm [reports/architecture.md](reports/architecture.md), [reports/dataset_reaudit_v2.md](reports/dataset_reaudit_v2.md), [reports/dataset_compatibility_audit.md](reports/dataset_compatibility_audit.md) và [reports/project_refactor_report.md](reports/project_refactor_report.md).
