# HANDOFF.md — Hướng dẫn tích hợp Unified Inference API cho Phúc & Claude

Tài liệu này dành cho **Phúc** và **Claude** tích hợp trực tiếp **5 mô hình phân loại địa hình đã khóa** vào hệ thống mô phỏng, Semantic Mapping và Navigation trên cùng repository GitHub `terrain-classification`.

> **Nguyên tắc khóa mô hình:** Tuyệt đối **không** train lại base model, không fit lại calibrator, không đổi fusion weights (`0.41 / 0.00 / 0.48 / 0.11`), không đổi confidence thresholds (`grass: 0.50, gravel: 0.80, hard_surface: 0.80, mulch: 0.50`), không đổi `Temperature T = 1.3414918799959246`, và không nạp `best_knn.joblib` trong `adaptive_ensemble`.

---

## 1. Đồng bộ code, giải nén checkpoint & chạy Smoke Test

Thực hiện từ thư mục gốc của repository `terrain-classification`:

```bash
# 1) Đồng bộ source code mới nhất từ GitHub
git pull

# 2) Đặt file checkpoints_handoff.zip (tải từ Google Drive) vào root repository và giải nén
unzip -o checkpoints_handoff.zip
```

Sau khi giải nén, các artifact sẽ nằm đúng tại `checkpoints/`:
- `checkpoints/knn/best_knn.joblib` *(712.8 MB — baseline KNN độc lập)*
- `checkpoints/svm/svm_20261211-122001/{svm.joblib, metadata.json}`
- `checkpoints/random_forest/random_forest_20261211-132821/{random_forest.joblib, metadata.json}`
- `checkpoints/cnn/rugd_hard_surface_data/EXP06_full_aug_multiscale_residual_seed42_20261212T084835Z/{best_model.pth, metadata.json, class_mapping.json, normalization.json}`
- `checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1/{ensemble_config.json, fusion_weights.json, confidence_thresholds.json, model_references.json, metadata.json, lock_manifest_checksums.json, calibration/*}`

```bash
# 3) Chạy smoke test bắt buộc (kiểm tra checksum 20 file, 5 mô hình, Early Exit/Fallback, không cần RUGD dataset)
python -m src.inference.smoke_test

# (Tùy chọn) Chạy unit + integration test đầy đủ cho API
python -m unittest tests/test_unified_inference.py -v
```

Nếu thấy `[PASS] ALL REPOSITORY UNIFIED INFERENCE SMOKE TESTS PASSED.`, toàn bộ code và checkpoint đã sẵn sàng tích hợp.

---

## 2. Dependencies & Tương thích môi trường

- Danh sách dependency chuẩn nằm trong [`requirements.txt`](requirements.txt) (`numpy`, `pandas`, `Pillow`, `PyYAML`, `joblib`, `scikit-learn`, `scikit-image`, `scipy`, `torch`, `torchvision`; thêm `opencv-python` khi đọc frame từ camera/ROS).
- Phiên bản đã kiểm thử trên máy training: **Python `3.11.18`**, `torch 2.15.0+cu132`, `torchvision 0.29.2`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `scipy 1.17.1`, `numpy 2.4.6`, `pandas 2.3.3`, `Pillow 12.3.0`, `scikit-image 0.26.0`, `PyYAML 6.0.4`.
- **Cảnh báo KNN:** `best_knn.joblib` được lưu bằng `scikit-learn 1.6.1`, khi load trên `1.9.1` sẽ in `InconsistentVersionWarning` (kết quả suy luận vẫn khớp). `adaptive_ensemble` có `w_knn=0.00` và `load_inactive=False` nên **không load** file này.
- **Nếu simulator xung đột Python/PyTorch/CUDA** (ví dụ Isaac Sim Python 3.10 hoặc ROS 2 system Python): tạo conda/venv riêng cho ML bằng `requirements.txt`, giữ `device="cpu"` nếu simulator cần toàn bộ VRAM GPU, hoặc gọi `python -m src.inference.batch_runner` / worker subprocess từ simulator.

---

## 3. Cách load 5 mô hình & Single / Batch Inference

```python
import cv2
import numpy as np
from src.inference import TerrainClassifier

# Chọn 1 trong 5 mô hình:
# "knn" | "svm" | "random_forest" | "cnn" | "adaptive_ensemble"
classifier = TerrainClassifier(
    model_name="adaptive_ensemble",
    device="auto",  # "auto" | "cpu" | "cuda"
)
```

### Single-patch inference
```python
# Nếu patch lấy từ OpenCV / ROS cv_bridge("bgr8"), BẮT BUỘC đổi BGR -> RGB trước:
patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)  # shape=(64, 64, 3), dtype=uint8

meta = {
    "sample_id": "roi_001",
    "frame_id": "front_cam_42",
    "timestamp": 1700000001.250,
    "patch_bbox": [192, 320, 64, 64],
    "camera_pose": [0.0, 0.0, 0.45, 0.0, 0.18, 0.0],
    "world_x": 2.45,
    "world_y": -0.32,
}

result = classifier.predict(patch_rgb, metadata=meta)
```

### Batch inference (khuyến nghị chạy theo frame ROI)
```python
# patches_rgb: np.ndarray shape (N, 64, 64, 3) uint8 hoặc list[(64, 64, 3) uint8]
results = classifier.predict_batch(patches_rgb, metadata_list=meta_list, cnn_batch_size=64)
```

### Batch CLI cho thư mục ảnh hoặc manifest CSV
```bash
python -m src.inference.batch_runner \
    --manifest path/to/patches_manifest.csv \
    --output path/to/predictions.csv \
    --model adaptive_ensemble \
    --device auto \
    --batch-size 64
```
*(Script giữ nguyên toàn bộ cột metadata đầu vào như `frame_id`, `timestamp`, `patch_bbox`, `camera_pose`, `world_x/y/z` cùng với các cột dự đoán.)*

---

## 4. Input / Output Contract

- **Input bắt buộc:** `numpy.ndarray` kiểu `uint8`, kích thước `(64, 64, 3)` (`predict`) hoặc `(N, 64, 64, 3)` (`predict_batch`), hệ màu **`RGB`** (không chuẩn hóa về float `[0, 1]` trước khi truyền vào; Color Histogram dùng `Pillow-HSV` và CNN tự chuẩn hóa bên trong).
- **Class Mapping cố định:** `grass: 0`, `gravel: 1`, `hard_surface: 2`, `mulch: 3`.
- **Output dict trên từng patch:**
  - `class_id` (`int`): nhãn dự đoán `0..3`
  - `class_name` (`str`): `"grass" | "gravel" | "hard_surface" | "mulch"`
  - `probabilities` (`list[float]`): 4 xác suất `[p_grass, p_gravel, p_hard_surface, p_mulch]` tổng bằng `1.0`
  - `confidence` (`float`): xác suất tại `class_id`
  - `active_models` (`list[str]`): danh sách mô hình thực sự chạy (`["cnn"]` khi Early Exit, `["cnn", "svm", "random_forest"]` khi Fallback, hoặc `[model_name]`)
  - `latency_ms` (`float`): thời gian suy luận trung bình trên mỗi patch (có `torch.cuda.synchronize` nếu dùng CUDA)
  - `early_exit` (`bool | None`): `True/False` đối với `adaptive_ensemble`; `None` đối với 4 mô hình đơn
  - `cnn_confidence` (`float | None`): max prob của CNN đối với `adaptive_ensemble` và `cnn`; `None` với `knn`/`svm`/`random_forest`
  - `metadata` (`dict | None`): bản sao nguyên vẹn metadata truyền vào (hoặc `None`)
- **Lưu ý riêng cho `svm` độc lập:** `class_id` giữ nguyên quyết định `LinearSVC.predict()` (khớp baseline `TEST02_SVM` `93.87%` Acc / `91.41%` Macro-F1), còn `probabilities` lấy từ `svm_calibrator.joblib` (`confidence = probabilities[class_id]`). Trong `adaptive_ensemble`, xác suất hiệu chỉnh được fusion trực tiếp bằng Weighted Soft Voting.

---

## 5. Hướng dẫn tích hợp với hệ thống Map & Navigation hiện tại (cho Claude bên Phúc)

1. **Audit codebase mô phỏng trước khi sửa:** Đọc cấu trúc package map, camera ROI, TF/projection và Nav2 đang có trên máy Phúc; **không phá vỡ** code navigation hoặc bản đồ hiện hành.
2. **Kiểm tra smoke test:** Chạy `python -m src.inference.smoke_test` trước khi viết code tích hợp.
3. **Dùng chung một pipeline đánh giá:** Thiết kế một wrapper node/module nhận `model_name` từ config để cả 5 mô hình (`knn`, `svm`, `random_forest`, `cnn`, `adaptive_ensemble`) dùng **cùng một pipeline** `Camera RGB -> Ground ROI -> Cắt patch 64x64 RGB -> TerrainClassifier.predict_batch() -> Spatial Projection -> Semantic Map`.
4. **Liên kết đúng tọa độ bản đồ:** Truyền `frame_id`, `timestamp`, `patch_bbox`, `camera_pose` / `world_x, world_y` qua `metadata` để Semantic Map nhận đúng tọa độ kèm `class_name` và `p_hard_surface = result["probabilities"][2]`.
5. **Tách biệt quy tắc Costmap:** Các ngưỡng chuyển xác suất/nhãn địa hình sang Nav2 costmap hoặc luật ưu tiên `hard_surface` thuộc phần mô phỏng/navigation, không sửa code hoặc config khóa trong `src/inference/`, `src/ensemble/` hay `checkpoints/`.
6. **Ghi nhận thực nghiệm:** Chạy kịch bản A -> B tái lập, lưu trajectory, semantic maps, navigation success rate, off-hard-surface rate, latency thực tế và Early Exit rate của `adaptive_ensemble` trên máy mô phỏng; ghi chú trung thực nếu xuất hiện domain shift từ dữ liệu RUGD thực tế sang môi trường 3D mô phỏng (`hard_surface` RUGD test chủ yếu là `asphalt`, chỉ có 1 patch `concrete`).
