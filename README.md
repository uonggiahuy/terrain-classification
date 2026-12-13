# Phân loại địa hình cho robot bằng Machine Learning, Deep Learning và Ensemble Learning

Dự án cuối kỳ môn **Học máy ứng dụng**. Hệ thống phân loại 4 lớp địa hình (`grass`, `gravel`, `hard_surface`, `mulch`) từ patch ảnh RGB 64×64 của bộ dữ liệu [RUGD](http://rugd.vision/), rồi đo ảnh hưởng của từng mô hình tới việc điều hướng robot TurtleBot 4 trong mô phỏng **Gazebo**.

**Câu hỏi nghiên cứu:** mô hình phân loại chính xác hơn có tạo ra bản đồ tốt hơn và giúp robot đi tốt hơn không?

**Phạm vi:** phân loại theo patch, không phải phân đoạn từng pixel. Điều hướng dùng Nav2 có sẵn; dự án không phát triển SLAM, học tăng cường hay thuật toán lập đường đi mới.

## 1. Phương pháp

```mermaid
flowchart LR
    A["Patch RGB 64×64"] --> B["Đặc trưng HSV + LBP + HOG<br/>(1.822 chiều)"] --> C["KNN / SVM / Random Forest"]
    A --> D["MSR-TerrainCNN"]
    C --> E["Adaptive Ensemble"]
    D --> E
    C & D & E --> F["Semantic map"] --> G["Costmap"] --> H["Nav2: A → B"]
```

| Thành phần | Thiết lập |
| --- | --- |
| Dữ liệu | `rugd_hard_surface_v1`: 173.180 patch, purity ≥ 0,80, từ 18 sequence. `hard_surface` gộp `asphalt` và `concrete` của RUGD |
| Chia tập | Theo sequence: 102.431 train / 32.940 validation / 37.809 test. Không sequence hay khung hình nào nằm ở hai tập |
| Đặc trưng | 48 HSV + 10 LBP + 1.764 HOG, dùng cho KNN, SVM và Random Forest. CNN nhận ảnh trực tiếp |
| Chọn mô hình | Macro-F1 trên validation; tập test chỉ dùng một lần sau khi khóa cấu hình |
| Ensemble | Ghép xác suất đã hiệu chỉnh của CNN, SVM, Random Forest; trọng số và ngưỡng chọn trên validation |

## 2. Kết quả phân loại (tập test RUGD)

| Mô hình | Accuracy | Balanced Accuracy | Macro-F1 | Độ trễ mỗi patch (ms) |
| --- | ---: | ---: | ---: | ---: |
| KNN | 0,945 | 0,898 | 0,918 | 140,05 |
| SVM (RBF, xấp xỉ Nyström 1.500 điểm mốc) | 0,939 | 0,900 | 0,914 | 13,01 |
| Random Forest (300 cây, độ sâu 12) | 0,939 | 0,893 | 0,909 | 12,56 |
| Custom CNN (EXP03) | 0,940 | 0,849 | 0,878 | 0,52 |
| MSR-TerrainCNN (EXP06) | 0,950 | 0,892 | 0,914 | 0,62 |
| **Adaptive Ensemble (ENS03)** | **0,950** | **0,906** | **0,925** | 2,22 |

Adaptive Ensemble chỉ gọi thêm SVM và Random Forest khi CNN chưa đủ chắc chắn (3,9% số patch); KNN có trọng số 0 nên không được nạp. Độ trễ đo với từng patch một, gồm cả trích đặc trưng. Nguồn: [final_test_report.md](results/metrics/ensemble/final_test_adaptive_ens_rugd_hs_v1/final_test_report.md).

## 3. Thực nghiệm trên Gazebo

TurtleBot 4 đi từ A đến B trên 3 map 10 × 10 m: `road` (đường rộng), `trail` (đường gravel giữa nền mulch), `dusk` (thiếu sáng, phải đi vòng). FN là tỉ lệ đường đi được bị chặn nhầm. Mỗi mô hình chạy 5 lượt mỗi map.

| Mô hình | `road`: mIoU / FN | `trail`: mIoU / FN | `dusk`: mIoU / FN | Tới đích |
| --- | ---: | ---: | ---: | ---: |
| KNN | 0,956 / 0,000 | 0,909 / 0,010 | 0,500 / 0,000 | 15/15 |
| SVM | 0,930 / 0,000 | 0,815 / 0,210 | 0,577 / 0,021 | 15/15 |
| Random Forest | 0,936 / 0,000 | 0,824 / 0,231 | 0,536 / 0,116 | 15/15 |
| MSR-TerrainCNN | 0,971 / 0,000 | 0,897 / 0,062 | 0,494 / 0,013 | 15/15 |
| Adaptive Ensemble | 0,966 / 0,000 | 0,879 / 0,100 | 0,492 / 0,026 | 15/15 |

**Trả lời câu hỏi nghiên cứu:** mô hình tốt hơn trên tập test không phải lúc nào cũng cho bản đồ tốt hơn: Adaptive Ensemble đứng đầu trên RUGD nhưng có mIoU thấp nhất khi thiếu sáng. Về điều hướng, mọi mô hình đều tới đích và không đi vào vùng cấm, nên thí nghiệm này chưa cho thấy khác biệt.

![Quỹ đạo trên từng bản đồ](results/figures/semantic_nav_comparison/trajectories.png)

Thiết kế, cách chạy và giới hạn: [experiments/sim_tb4_semantic_nav](experiments/sim_tb4_semantic_nav/README.md).

## 4. Cài đặt và chạy

```bash
conda create -n ML-terrain python=3.11 && conda activate ML-terrain
python -m pip install -r requirements.txt
jupyter lab src/training/train_svm.ipynb      # huấn luyện; tương tự cho các mô hình khác
python -m unittest discover -s tests          # kiểm tra offline
```

Dataset và checkpoint không nằm trong Git: đặt dữ liệu vào `data/rugd_hard_surface_data/`, checkpoint lấy theo [HANDOFF.md](HANDOFF.md) rồi kiểm tra bằng `python -m src.inference.smoke_test`. Nếu chỉ SVM báo lệch xác suất cỡ 1e-5, chạy lại với `OPENBLAS_CORETYPE=Haswell`: đó là sai số làm tròn khác nhau giữa các CPU. Phần mô phỏng cần thêm Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress và TurtleBot 4.

## 5. Cấu trúc thư mục

```text
configs/        Cấu hình YAML cho dữ liệu, đặc trưng và từng mô hình
src/            preprocessing, features, models, training, evaluation, inference, simulation
experiments/    sim_tb4_semantic_nav (thực nghiệm Gazebo), sim_tb4_terrain_gate (launch, ánh sáng dùng chung)
results/        Số liệu, hình và dự đoán theo từng lần chạy
reports/        Kiến trúc và các báo cáo kiểm tra dữ liệu
tests/          Kiểm tra offline, không cần dataset hay simulator
```

## 6. Tiến độ và phân công

| Hạng mục | Phụ trách | Trạng thái |
| --- | --- | --- |
| Tiền xử lý dữ liệu, đặc trưng | Bùi Mạnh Dũng | Xong |
| KNN | Bùi Mạnh Dũng | Xong |
| SVM, Random Forest | Đinh Văn Phúc | Xong |
| Custom CNN, MSR-TerrainCNN | Uông Gia Huy (trưởng nhóm) | Xong |
| Mô phỏng Gazebo | Đinh Văn Phúc, cả nhóm tích hợp | Xong, đủ 5 mô hình trên 3 map |
| Adaptive Ensemble, API suy luận chung `TerrainClassifier` | Uông Gia Huy, cả nhóm tích hợp | Xong |
| Suy luận thời gian thực từ camera/video | Cả nhóm | Chưa làm |

Quy tắc làm việc của nhóm: [AGENTS.md](AGENTS.md). Kiến trúc chi tiết: [reports/architecture.md](reports/architecture.md).
