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

### 4.1. Dataset nguồn (không tải lại, không trích xuất lại)
- Bộ dữ liệu patch ảnh RGB **64×64** đã được preprocessing sẵn tại `data/datasets/rugd_data/` (**136.060 ảnh PNG**, **18 sequence**, ngưỡng purity ≥ 0.80, `seed = 42`).
- Nhãn gốc từ `WilliamBonilla62/RUGD` ánh xạ `rock-bed` → `rock`; 5 lớp mục tiêu: `asphalt`, `dirt`, `grass`, `gravel`, `rock` (mapping chuẩn đề xuất trong `configs/dataset.yaml`: `asphalt=0, dirt=1, grass=2, gravel=3, rock=4`).
- **Quy tắc bất biến:** Không tải lại RUGD, không chạy lại patch extraction, không xóa/di chuyển/sao chép hàng loạt `data/datasets/rugd_data/patches/`, không đổi kích thước hay nhãn patch.

### 4.2. Nhánh Traditional ML (KNN, SVM, Random Forest)
- Sử dụng file đặc trưng đã đồng bộ `rugd_seq_split_v2`: `data/datasets/results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv` (**136.060 dòng × 1.831 cột** = 9 cột metadata + **1.822 đặc trưng thô chưa scale**: 48 HSV + 10 LBP + 1.764 HOG, dùng chung cho cả **KNN, SVM và Random Forest**).
- File `data/datasets/features_hsv_lbp_hog-001.csv` được giữ nguyên ở trạng thái read-only như bản lưu trữ `v1` cũ (legacy), **không** dùng mặc định cho huấn luyện mới.
- Không chạy lại feature extraction và không áp dụng cấu hình undersampling của CNN lên KNN/SVM/RF.
- Chỉ fit `StandardScaler` hoặc các phép biến đổi học tham số trên tập **Train** bên trong `sklearn.pipeline.Pipeline`.

### 4.3. Nhánh Custom CNN (Full & Reduced)
- CNN nhận trực tiếp **ảnh RGB 64×64** (không dùng vector HSV/LBP/HOG) thông qua Custom PyTorch `Dataset` đọc CSV manifest tại `data/datasets/results_CNN/rugd_cnn_output/`:
  - **Full (`manifest_full.csv`):** 79.392 patch Train (toàn bộ Train của split mới).
  - **Reduced (`manifest_reduced.csv`):** 34.138 patch Train đã undersampling (`caps={"grass": 15000, "gravel": 8000}`, `per_frame_cap=8`, `seed=42`).
  - Cả hai biến thể dùng chung nguyên vẹn tập **Validation (26.350 patch)** và **Test (30.318 patch)**.
- **Bắt buộc:** Đọc cột `split` trong manifest làm nguồn chân lý; **không** dùng `ImageFolder`, **không** dùng `random_split` và **không** suy luận split từ tên thư mục trong `patch_path` (41.713/136.060 dòng có tên thư mục cũ khác cột `split` mới).

### 4.4. Kiểm tra tương thích & Trạng thái Data Leakage (`v2` — Đã giải quyết)
- Re-audit thực tế tại [reports/dataset_reaudit_v2.md](reports/dataset_reaudit_v2.md) và [reports/dataset_compatibility_audit.md](reports/dataset_compatibility_audit.md) xác nhận:
  - `features_hsv_lbp_hog_new_split.csv` giữ nguyên chính xác **136.060 vector đặc trưng gốc** (0/136.060 sai lệch hash so với file cũ) và đã đồng bộ hoàn toàn sang **`rugd_seq_split_v2`** (`train=79.392`, `val=26.350`, `test=30.318`).
  - **0 Data Leakage** trên cả 3 cấp độ (`patch_path`, `sequence`, `(sequence, frame)`) giữa Traditional ML và CNN Full/Reduced.
  - Tập **Validation (26.350)** và **Test (30.318)** giữa `Traditional ML`, `CNN Full` và `CNN Reduced` trùng khớp **100%**.
  - **Kết luận:** Blocker Data Leakage từ lần audit `v1` **đã được giải quyết**; toàn nhóm có thể bắt đầu huấn luyện chính thức ngay.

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
