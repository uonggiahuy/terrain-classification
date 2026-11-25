# Terrain Classification

Dự án học máy ứng dụng phân loại **5 loại địa hình** từ RGB patch của robot,
sử dụng dataset semantic segmentation [RUGD](http://rugd.vision/).
Hiện tại chỉ có scaffold và smoke tests offline: chưa tải dataset, triển khai
feature/model, huấn luyện hoặc công bố kết quả.

## Môi trường và kiểm tra

Dùng Python **3.11+** và conda env đã có `ML-terrain`:

```bash
conda activate ML-terrain
python --version
# Cài dependency khi bắt đầu triển khai; smoke tests hiện tại không cần:
python -m pip install -r requirements.txt
python -m compileall src
python -m unittest discover -s tests -v
```

Chạy lệnh từ thư mục gốc repository. Smoke tests chỉ dùng thư viện chuẩn,
không cần mạng, RUGD, PyTorch hay GPU. Module model chỉ chứa docstring/TODO;
import không tải dữ liệu hoặc khởi động training. Cài PyTorch/torchvision và
Streamlit ở bước CNN/demo theo CPU/CUDA thực tế. Requirements chưa phải lockfile
đã kiểm thử cho pipeline; ghi lại phiên bản chính xác khi chạy thí nghiệm.

## Pipeline dự kiến

1. Xác minh cấu trúc RUGD, cặp RGB/mask và taxonomy gốc. Chọn 5 lớp đích và
   lưu mapping từ nhãn mask sang lớp dự án. **Chưa chốt tên lớp hoặc ID**;
   không suy ra nhãn từ RGB.
2. Chia **scene/sequence trước khi cắt patch** thành train/validation/test;
   nhóm recording liên quan phải ở cùng một tập. Lưu manifest và seed ổn định
   trong `data/splits/`; không chia ngẫu nhiên patch từ cùng sequence.
3. Cắt RGB và mask tương ứng. Nhãn patch lấy từ mask. Thử patch 64/128 pixel
   và purity 0.80 ở bước dữ liệu; cấu hình và kiểm thử quy tắc tie,
   ignored/unmapped pixels và patch mơ hồ trước khi trích xuất.
4. ML truyền thống: Color Histogram, LBP, HOG và tổ hợp feature cố định chiều
   → KNN, SVM, Random Forest. Scaler, transform, selection và oversampling chỉ
   fit trên train, dùng pipeline để tránh leakage.
5. Deep learning: RGB patch → CNN có giám sát, augmentation chỉ trên train.
   Cả bốn model dùng cùng mapping và cùng held-out split.
6. Tune trên validation, giữ test nguyên vẹn để đánh giá cuối cùng một lần.
   Báo Accuracy, Precision/Recall/F1 từng lớp, Macro-F1, confusion matrix và
   inference latency cùng điều kiện đo. Phân tích lỗi và hyperparameter;
   không mặc định CNN thắng. K-Means chỉ là nhánh clustering khám phá tùy chọn.

`configs/project.json` chỉ là metadata scaffold, chưa phải config chạy pipeline.
Mapping 5 lớp để trống có chủ ý, cần xác minh ở bước dữ liệu.

## Cấu trúc

```text
.agents/skills/          # 6 skills, giữ nguyên
AGENTS.md               # Quy tắc làm việc, giữ nguyên
configs/project.json    # Metadata và seed ban đầu
data/
  raw/                  # RUGD cục bộ
  processed/            # Patch/features cục bộ
  splits/               # Manifest văn bản
src/
  __init__.py
  preprocessing/        # RGB-mask, split, patch (bước sau)
  features/             # Color Histogram/LBP/HOG (bước sau)
  models/
    knn.py
    svm.py
    random_forest.py
    cnn.py
  evaluation/           # Metrics và phân tích lỗi (bước sau)
  demo/                 # Demo tích hợp (bước sau)
experiments/            # Script thí nghiệm (bước sau)
results/                # Summary nhỏ; artifact lớn bị ignore
reports/                # Báo cáo, ghi chú
tests/                  # Smoke tests offline
requirements.txt
.gitignore
```

Thư mục rỗng có `.gitkeep`; package Python có `__init__.py`.

## Phân công

| Thành viên | Trách nhiệm |
| --- | --- |
| Uông Gia Huy (Lead) | Kiến trúc, CNN, tích hợp, demo, final review |
| Bùi Mạnh Dũng | RUGD, nhãn patch, Color Histogram/LBP/HOG, KNN |
| Đinh Văn Phúc | SVM, Random Forest, tuning, so sánh model, phân tích lỗi |

## Phát triển từng bước

Đọc `AGENTS.md` và skill phù hợp trong `.agents/skills/` trước mỗi nhiệm vụ.
Tiếp theo: xác minh mapping/split → xử lý mask/patch có test tổng hợp → feature
→ model truyền thống/CNN → đánh giá chung → demo/báo cáo.
Không triển khai toàn bộ pipeline trong bước bootstrap.

Dùng type hints và docstring cho hàm public, đường dẫn tương đối và config.
Khi triển khai xử lý ảnh, thêm unit test với RGB/mask tổng hợp, không phụ thuộc
mạng hoặc dataset thật. Ghi config, seed, split ID, code revision, phiên bản
package và phần cứng mỗi thí nghiệm. Lưu snapshot môi trường cục bộ bằng:

```bash
python -m pip freeze > results/environment.txt
```

Không commit RUGD, ảnh/mask, feature lớn, weights, secrets, checkpoint hay log.
`.gitignore` giữ placeholder, config và summary văn bản nhỏ. Kiểm tra `git status`
và staged diff trước commit; ignore không thay thế việc kiểm tra dữ liệu.
Giữ nguyên AGENTS.md và 6 skill; không ghi đè công việc có sẵn hoặc force push.
