# Kiến trúc Hệ thống — Terrain Classification

## 1. Tổng quan kiến trúc

Dự án **Phân loại địa hình cho robot sử dụng Machine Learning, Deep Learning và Ensemble Learning trên môi trường mô phỏng Gazebo** được tổ chức theo kiến trúc **configuration-driven**, **notebook-first training**, và **modular Python packages** dưới `src/`.

Phạm vi kỹ thuật hiện tại là **patch-level terrain classification** trên patch RGB **64×64** cho 4 lớp (`grass`, `gravel`, `hard_surface`, `mulch`), không phải pixel-level semantic segmentation và không bao gồm RL/SLAM/navigation/path planning.

```mermaid
flowchart TB
    subgraph Data["Nguồn dữ liệu cố định (data/datasets/)"]
        Patches["rugd_data/patches/ (136,060 RGB 64×64 PNG)"]
        ML_CSV["results_ML/rugd_knn_output/features_hsv_lbp_hog_new_split.csv (1822-d, v2)"]
        CNN_Man["results_CNN/rugd_cnn_output/manifest_{full,reduced}.csv"]
    end

    subgraph Configs["Cấu hình tập trung (configs/*.yaml)"]
        C_Data["dataset.yaml"]
        C_Feat["features.yaml"]
        C_Models["knn / svm / random_forest / cnn.yaml"]
        C_Ens["ensemble / inference / simulation.yaml"]
    end

    subgraph Training["Notebook-First Training (src/training/)"]
        T_ML["train_{knn,svm,random_forest}.ipynb"]
        T_CNN["train_cnn.ipynb"]
        T_Ens["train_ensemble.ipynb"]
    end

    subgraph Shared["Module dùng chung (src/)"]
        S_Feat["src/features/FeatureExtractor"]
        S_Mod["src/models/{knn,svm,random_forest,cnn,ensemble}.py"]
        S_Eval["src/evaluation/{metrics,visualization}.py"]
        S_Inf["src/inference/{model_loader,predictor,patch_predictor,realtime_predictor}.py"]
        S_Sim["src/simulation/{camera_interface,terrain_classifier,robot_demo}.py"]
    end

    Patches --> ML_CSV --> T_ML
    Patches --> CNN_Man --> T_CNN
    C_Data --> Training
    C_Models --> Training
    T_ML --> S_Mod
    T_CNN --> S_Mod
    S_Mod --> T_Ens
    S_Feat --> S_Inf
    S_Mod --> S_Inf
    S_Inf --> S_Sim
```

---

## 2. Cấu trúc module và phân quyền

| Thành phần | Vị trí | Trách nhiệm / Trạng thái |
| --- | --- | --- |
| Preprocessing & Audits | `src/preprocessing/` | Scaffold (`dataset.py`, `split_dataset.py`, `patch_extraction.py`) + notebook nguồn của Dũng (`RUGD_Tuan1_Colab.ipynb`, `RUGD_Chuan_bi_KNN.ipynb`) |
| Feature Extraction | `src/features/` | **Implemented**: `color_histogram.py` (48), `lbp.py` (10), `hog.py` (1764), `feature_extractor.py` (1822-d), `dataset_features.py` |
| Models | `src/models/` | `knn.py` (Dũng), `svm.py` & `random_forest.py` (Phúc), `cnn.py` (Huy), `ensemble.py` (Nhóm) |
| Training Entrypoints | `src/training/` | **Notebook-first**: `train_knn.ipynb`, `train_svm.ipynb`, `train_random_forest.ipynb`, `train_cnn.ipynb`, `train_ensemble.ipynb` |
| Evaluation | `src/evaluation/` | Scaffold: `metrics.py`, `visualization.py`, `compare_models.ipynb` |
| Ensemble | `src/ensemble/` | **Implemented**: hiệu chỉnh xác suất, ngưỡng theo lớp, `adaptive_ensemble.py` |
| Inference & Realtime | `src/inference/` | **Implemented**: `TerrainClassifier` (`predictor.py`, `model_loader.py`), `batch_runner.py`, `smoke_test.py`; chưa làm: `realtime_predictor.py` |
| Mô phỏng Gazebo + Nav2 | `experiments/sim_tb4_semantic_nav/`, `src/simulation/semantic_mapping.py` | Đã chạy 3 map với cả 5 mô hình. Các module còn lại trong `src/simulation/` là scaffold Isaac Sim không dùng |
| Future App Placeholders | `src/backend/`, `frontend/` | README-only reserved directories (không mở rộng ở giai đoạn này) |

---

## 3. Thiết kế Configuration-Driven (9 file YAML)

- `configs/dataset.yaml`: Nguồn chung duy nhất cho `seed: 42`, `class_names`, canonical `class_mapping` (`asphalt: 0, dirt: 1, grass: 2, gravel: 3, rock: 4`), đường dẫn tương đối tới dataset nguồn (`results_ML/rugd_knn_output/`, `results_CNN/rugd_cnn_output/`, `rugd_data/`), quy ước split `rugd_seq_split_v2` đã đồng bộ không rò rỉ và hai biến thể CNN (`full`, `reduced`).
- `configs/features.yaml`: Tham số cố định của pipeline HSV + LBP + HOG (1.822 chiều, `stage: implemented`).
- `configs/knn.yaml`, `configs/svm.yaml`, `configs/random_forest.yaml`: Baseline & search grid cho từng mô hình cổ điển, ghi nhận nhánh `traditional_ml_features_csv`, yêu cầu đồng bộ split `rugd_seq_split_v2` và ghi chú xác suất (đặc biệt SVM cần probability/calibration cho Soft Voting).
- `configs/cnn.yaml`: Cấu hình baseline Custom CNN (`filters: [32, 64, 128]`, `dropout: 0.3`, `epochs: 30`, `batch_size: 64`, `learning_rate: 0.001`, `optimizer: adam`, `loss: cross_entropy`, `early_stopping_patience: 7`, `selection_metric: macro_f1`, `dataset.variant: full`). Là nguồn đồng bộ duy nhất với cell cấu hình tập trung trong `src/training/train_cnn.ipynb`.
- `configs/ensemble.yaml`: Cấu hình thành phần, phương pháp kết hợp (`hard_voting`, `soft_voting`, `weighted_soft_voting`), `selected_method: null` (chỉ chốt sau Validation).
- `configs/inference.yaml`: Cấu hình batch/device/ROI/confidence threshold/realtime overlay & benchmark warmup.
- `configs/simulation.yaml`: Scaffold Isaac Sim cũ, không dùng. Cấu hình Gazebo nằm ở `experiments/sim_tb4_semantic_nav/config.yaml` và `scenarios/*.yaml`.

---

## 4. Chuẩn giao tiếp mô hình (Standardized Model Interface)

Định nghĩa tại `src/inference/patch_predictor.py` (`PredictionResult`, `ClassMappingContract`, `BasePatchPredictor`):

```mermaid
flowchart LR
    Input["RGB Patch uint8 (64, 64, 3)"] --> ML["Traditional ML<br/>FeatureExtractor → Fitted Pipeline"]
    Input --> CNN["Custom CNN<br/>CNN Normalize Transform → PyTorch eval()"]
    ML --> Out["PredictionResult<br/>{predicted_class, predicted_class_index,<br/>confidence, probabilities}"]
    CNN --> Out
    Out --> Ens["TerrainEnsemble<br/>(Align probabilities by class name)"]
```

- **Quy tắc an toàn bắt buộc:**
  1. Không giả định thứ tự index nội bộ của `sklearn` (`classes_`) và `PyTorch` trùng nhau; luôn align theo **tên lớp** (`class_names`).
  2. `confidence` / softmax thô chưa qua hiệu chỉnh không được diễn giải là xác suất đã hiệu chỉnh.
  3. SVM phải bật `probability=True` hoặc qua `CalibratedClassifierCV` (fit trên Train/CV) trước khi tham gia Soft Voting.

---

## 5. Checkpoint, Experiment Tracking và Tách biệt Môi trường

- **Checkpoints (`checkpoints/<model>/<experiment_id>/`):** Tạo thư mục độc quyền (`exist_ok=False`), chứa `<model>.joblib` / `model.pth` / `ensemble_config.json` cùng `metadata.json` đầy đủ (model name, `class_names`, `class_to_index`, `dataset_version`, `split_identifier`, `dataset_variant`, `patch_size`, feature/normalization/architecture config, hyperparameters, `seed`, `validation_metrics`, timestamp, Git SHA, package versions).
- **Experiment Results:** `results/metrics/<model>/<experiment_id>/`, `results/figures/<experiment_id>/`, `results/predictions/<experiment_id>/`.
- **Tách biệt môi trường Gazebo:** Training/Evaluation chạy trên conda env `ML-terrain` (Python 3.11.18, PyTorch 2.15.0+cu132, CUDA 13.2, RTX 4060 Laptop GPU). Gazebo và ROS 2 chạy bằng Python hệ thống (3.10), không trộn vào `requirements.txt`.

---

## 6. Mức độ sẵn sàng cho bước tiếp theo (`src/training/train_cnn.ipynb`)

- `configs/dataset.yaml` đã trỏ đúng tới `manifest_full.csv`, `manifest_reduced.csv` và `data/datasets/rugd_data/`.
- `configs/cnn.yaml` đã cập nhật đầy đủ baseline hyperparameters & artifact paths.
- `ML-terrain` có sẵn PyTorch `2.15.0+cu132` với CUDA (`NVIDIA GeForce RTX 4060 Laptop GPU`).
- Các module `src/models/cnn.py` và `src/training/train_cnn.ipynb` đã sẵn sàng để Huy triển khai Custom PyTorch `Dataset` (đọc cột `split` từ manifest), Custom CNN architecture, vòng lặp training, validation Macro-F1 và lưu checkpoint thật.
