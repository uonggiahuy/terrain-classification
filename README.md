# Phân loại địa hình cho robot từ ảnh RGB

Dự án cuối kỳ môn **Học máy ứng dụng**. Hệ thống nhìn mặt đất qua camera, nhận ra bốn loại địa hình (`grass`, `gravel`, `hard_surface`, `mulch`), rồi dùng kết quả đó để robot TurtleBot 4 tự tìm đường trong mô phỏng Gazebo.

![Giao diện demo: robot đi trên mặt đường đã nhận dạng](reports/final_report/figures/sim_realtime_gui.jpg)

Dự án trả lời hai câu hỏi:

1. **Mô hình nào phân loại tốt hơn?** Trên tập Test, Adaptive Ensemble cao nhất với Macro-F1 0,925. Bốn mô hình đơn gần như ngang nhau (0,909–0,918).
2. **Lỗi phân loại ảnh hưởng thế nào đến robot?** Trong mô phỏng, cả năm mô hình đều đưa robot tới đích. Khác biệt nằm ở chất lượng bản đồ, và thứ hạng trên tập Test không giữ nguyên khi thiếu sáng.

## Cách hoạt động

```mermaid
flowchart LR
    A["Ảnh camera"] --> B["Patch RGB 64×64"]
    B --> C["HSV + LBP + HOG"] --> D["KNN / SVM / Random Forest"]
    B --> E["MSR-TerrainCNN"]
    D --> F["Adaptive Ensemble"]
    E --> F
    D & E & F --> G["Bản đồ địa hình"] --> H["Nav2 dẫn đường A → B"]
```

- **Dữ liệu:** 173.180 patch cắt từ bộ [RUGD](http://rugd.vision/), chia theo chuỗi ảnh để không rò rỉ: 102.431 train, 32.940 validation, 37.809 test. `hard_surface` gộp `asphalt` và `concrete`.
- **Mô hình truyền thống** dùng 1.822 đặc trưng màu và kết cấu. **CNN** nhận ảnh trực tiếp.
- **Adaptive Ensemble** dùng CNN trước, chỉ hỏi thêm SVM và Random Forest khi CNN chưa đủ chắc chắn (3,9% số patch Test).

## Kết quả trên tập Test

| Mô hình | Accuracy | Balanced Accuracy | Macro-F1 | Thời gian mỗi patch (ms) |
| --- | ---: | ---: | ---: | ---: |
| KNN | 0,945 | 0,898 | 0,918 | 140,05 |
| SVM (RBF) | 0,939 | 0,900 | 0,914 | 13,01 |
| Random Forest | 0,939 | 0,893 | 0,909 | 12,56 |
| MSR-TerrainCNN | 0,950 | 0,892 | 0,914 | 0,62 |
| **Adaptive Ensemble** | **0,950** | **0,906** | **0,925** | 2,22 |

Mô hình được chọn bằng Macro-F1 trên Validation. Số liệu đầy đủ: [final_test_report.md](results/metrics/ensemble/final_test_adaptive_ens_rugd_hs_v1/final_test_report.md).

## Kết quả trong mô phỏng

Robot đi từ A đến B trên ba khu vực 10 × 10 m: **đường cứng** giữa bãi cỏ, **lối sỏi** trong rừng, và đường cứng **trời tối** có chỗ chắn phải đi vòng.

| Thí nghiệm | Bản đồ | Số lượt | Tới đích | Vào vùng cấm |
| --- | --- | ---: | ---: | --- |
| Bản đồ tạo sẵn | Dựng từ 400 ảnh trước khi robot chạy | 90 | 90 | Không |
| Thời gian thực | Trống lúc xuất phát, robot tự dựng khi chạy | 16 | 16 | Một lượt KNN, 0,29 m |

90 lượt gồm 75 lượt của năm mô hình và 15 lượt với bản đồ chuẩn. 16 lượt thời gian thực được chạy sau khi đã chỉnh cách chọn đường qua các lượt thử thất bại. Số lượt còn ít, nên kết quả này chưa cho biết tỉ lệ thành công thật hay mô hình nào dẫn đường tốt hơn.

![Bản đồ robot tự dựng và đường đi của từng mô hình](results/figures/realtime_demo_20261216/runs.png)

Thiết kế, số liệu từng mô hình và giới hạn: [experiments/sim_tb4_semantic_nav](experiments/sim_tb4_semantic_nav/README.md).

## Cài đặt

```bash
conda create -n ML-terrain python=3.11 && conda activate ML-terrain
python -m pip install -r requirements.txt
```

Dữ liệu và trọng số mô hình không nằm trong Git vì quá lớn. Tải các mô hình đã huấn luyện từ [Google Drive](https://drive.google.com/drive/folders/1Qix4fR-s0fbgEPF_xNLPiLD3CX3SpLiq); dữ liệu patch thì liên hệ nhóm để lấy. Sau đó đặt như sau:

| Cần có | Đặt vào | Dùng để |
| --- | --- | --- |
| Dữ liệu patch RUGD | `data/rugd_hard_surface_data/` | Huấn luyện, tạo texture cho mô phỏng |
| [`checkpoints_handoff.zip`](https://drive.google.com/drive/folders/1Qix4fR-s0fbgEPF_xNLPiLD3CX3SpLiq) (mô hình đã huấn luyện) | Giải nén tại thư mục gốc, ra `checkpoints/` | Dự đoán, mô phỏng |

Kiểm tra cài đặt:

```bash
python -m src.inference.smoke_test      # đủ trọng số và năm mô hình chạy đúng
python -m unittest discover -s tests    # toàn bộ kiểm thử
```

Nếu chỉ SVM báo lệch xác suất rất nhỏ, chạy lại với `OPENBLAS_CORETYPE=Haswell` ở đầu lệnh. Đó là sai số làm tròn khác nhau giữa các CPU.

## Sử dụng

**Dự đoán một patch**

```python
from src.inference import TerrainClassifier

classifier = TerrainClassifier("adaptive_ensemble", device="auto")  # hoặc knn, svm, random_forest, cnn
result = classifier.predict(patch)       # mảng uint8 (64, 64, 3), hệ màu RGB
print(result["class_name"], result["confidence"])
```

Ảnh đọc bằng OpenCV là BGR, cần đổi sang RGB trước. Với nhiều patch, dùng `predict_batch`.

**Huấn luyện lại:** mở notebook tương ứng trong `src/training/`, ví dụ `jupyter lab src/training/train_svm.ipynb`.

**Demo thời gian thực:** cần thêm Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress và TurtleBot 4.

```bash
cd experiments/sim_tb4_semantic_nav
python make_world.py                     # chỉ cần chạy một lần
./realtime/run_demo.sh                   # mở http://127.0.0.1:8765
```

## Cấu trúc thư mục

```text
configs/        Cấu hình dữ liệu, đặc trưng và từng mô hình
src/            Mã nguồn: tiền xử lý, đặc trưng, mô hình, huấn luyện, dự đoán, mô phỏng
experiments/    Thí nghiệm Gazebo và demo thời gian thực
results/        Số liệu và hình theo từng lần chạy
reports/        Báo cáo LaTeX (final_report/) và tài liệu kiến trúc
tests/          Kiểm thử tự động
```

## Giới hạn

- Gán một nhãn cho mỗi patch, không phân đoạn từng điểm ảnh, và chỉ có bốn lớp.
- `hard_surface` có ít dữ liệu nhất và hay bị nhầm sang `gravel`. Khi thiếu sáng, `gravel` hay bị nhầm thành `mulch`.
- Chưa thử trên robot thật. Trong mô phỏng, robot được cho biết chính xác vị trí của mình.

Tài liệu khác: [kiến trúc](reports/architecture.md), [quy tắc làm việc của nhóm](AGENTS.md).
