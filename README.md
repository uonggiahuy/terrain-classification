# Terrain Classification — Học máy ứng dụng

Dự án cuối kỳ của nhóm 3 sinh viên, phân loại 5 loại địa hình từ RGB patch của
robot bằng **KNN, SVM, Random Forest và CNN có giám sát** trên
[RUGD](http://rugd.vision/). Các lớp dự kiến: **grass, dirt, gravel, rock,
asphalt**. Tên lớp và ánh xạ ID/màu mask phải được xác nhận khi khảo sát dataset.
K-Means là thí nghiệm khám phá tùy chọn, không thay thế các model có giám sát.

Trọng tâm: hiểu dữ liệu, đặc trưng, thuật toán, siêu tham số, thiết kế thí nghiệm
và nguyên nhân sai. Hiện repository chỉ là **scaffold kiến trúc**: chưa có
pipeline thực thi, dataset, model đã train, checkpoint hay kết quả thực nghiệm.
Các notebook chỉ chạy setup và TODO; chạy hết template không có nghĩa đã train.
Backend và frontend được dành cho giai đoạn sau.

## 1. Thành viên và phạm vi bàn giao

| Thành viên | Phụ trách |
| --- | --- |
| Uông Gia Huy — Lead | CNN, `train_cnn.ipynb`, `infer_cnn.ipynb`, kiến trúc chung, review và tích hợp |
| Bùi Mạnh Dũng | RUGD, preprocessing, Color Histogram/LBP/HOG, notebook train/infer KNN, phân tích dữ liệu và đặc trưng |
| Đinh Văn Phúc | SVM, Random Forest, notebook train/infer tương ứng, evaluation, optimization và so sánh model |

Mỗi model cần bàn giao module Python, notebook training, notebook inference,
config sử dụng, checkpoint **thật sau training**, metadata, metrics/biểu đồ,
nhận xét và hướng dẫn tái lập. Weights/dữ liệu lớn chia sẻ qua kho ngoài Git;
ghi địa chỉ, phiên bản/checksum và cách tải trong hướng dẫn bàn giao, không đưa
credentials vào repository. Không tạo model file hay số liệu giả để lấp chỗ trống.

## 2. Kiến trúc và pipeline

1. **RUGD → kiểm tra dữ liệu:** ghép đúng RGB/mask, kích thước và scene;
   xác minh taxonomy và mapping 5 lớp. Nhãn patch luôn lấy từ mask.
2. **Chia scene/sequence → patch:** chia train/validation/test trước khi cắt.
   Recording liên quan thuộc cùng một tập; lưu manifest/seed ổn định. Không chia
   ngẫu nhiên patch từ cùng cảnh sang nhiều tập.
3. **Preprocessing:** cắt RGB/mask cùng tọa độ, xác định purity, ignored pixels,
   tie, unmapped labels và cách xử lý biên. Giá trị 64/128 pixel và purity 0.80
   trong config là điểm khởi đầu, chưa phải kết luận thực nghiệm.
4. **ML truyền thống:** Color Histogram/LBP/HOG → vector có chiều/thứ tự cố định
   → fitted pipeline KNN/SVM/RF. Chỉ fit scaler/transform/selection/oversampling
   trên train, không fit trên validation/test. RF có thể không cần scaling.
5. **CNN:** RGB patch → resize/normalize → CNN; augmentation chỉ cho train.
6. **Training → checkpoint:** chọn feature/hyperparameter bằng validation,
   ưu tiên Macro-F1, khóa cấu hình và lưu model cùng metadata.
7. **Inference:** đọc metadata, load đúng model và tái sử dụng preprocessing;
   ảnh mới → patch → feature hoặc RGB tensor → dự đoán. Không fit lại scaler.
8. **Evaluation:** bốn model cùng mapping/split; test chỉ đánh giá cuối sau khi
   khóa cấu hình. Báo Accuracy, Precision/Recall/F1 từng lớp, Macro-F1,
   confusion matrix, training time và inference latency. Không mặc định CNN thắng.

```text
terrain-classification/
├── .agents/skills/                 # 7 skills, gồm model-inference
├── AGENTS.md                       # Quy tắc cho Codex và nhóm
├── data/{raw,processed,splits}/     # Bytes cục bộ; manifest nhỏ được version
├── src/
│   ├── __init__.py
│   ├── preprocessing/              # dataset.py, split_dataset.py, patch_extraction.py
│   ├── features/                   # color_histogram.py, lbp.py, hog.py, feature_extractor.py
│   ├── models/                     # knn.py, svm.py, random_forest.py, cnn.py
│   ├── training/                   # train_{knn,svm,random_forest,cnn}.ipynb
│   ├── inference/                  # infer_<model>.ipynb, predictor.py, model_loader.py
│   ├── evaluation/                 # metrics.py, visualization.py, compare_models.ipynb
│   └── backend/README.md           # Reserved for future development
├── frontend/README.md              # Reserved for future development
├── checkpoints/{knn,svm,random_forest,cnn}/
├── experiments/                    # data_analysis, feature_analysis, kmeans_clustering.ipynb
├── configs/                        # dataset, features, knn, svm, random_forest, cnn.yaml
├── results/
│   ├── metrics/{knn,svm,random_forest,cnn}/
│   ├── figures/
│   └── predictions/
├── reports/                        # Báo cáo và nhận xét
├── tests/                          # Smoke tests offline
├── requirements.txt
├── .gitignore
└── README.md
```

Các package Python có `__init__.py`; thư mục rỗng cần theo dõi có `.gitkeep`.
`src/demo/` cũ chỉ chứa một docstring placeholder, được thay bằng hướng dẫn
backend/frontend dành cho tương lai; không có thuật toán hoặc UI được di chuyển.
`configs/project.json` cũ được chuyển sang `configs/dataset.yaml`, giữ seed 42,
5 lớp và mapping chưa xác nhận. Đây là nguồn chung cho seed, dữ liệu và split;
config từng model tham chiếu dataset/features, không sao chép các giá trị này.
Chưa cài hoặc triển khai FastAPI, React, Vite, Streamlit, API hay database.

## 3. Cài môi trường Python 3.11

Clone qua SSH (cần tài khoản GitHub đã cấu hình SSH key):

```bash
git clone git@github.com:uonggiahuy/terrain-classification.git
cd terrain-classification
```

Tạo và kích hoạt virtual environment trên Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt: dùng `.venv\Scripts\activate.bat`.
Nếu đã có conda env `ML-terrain`, dùng `conda activate ML-terrain` thay cho tạo
venv mới. Kiểm tra `python --version` là Python 3.11+.

```bash
python -m pip install -r requirements.txt
python -m ipykernel install --user --name terrain-classification --display-name "Terrain Classification (Python 3.11)"
```

Trong VS Code, cài hỗ trợ Python/Jupyter, mở notebook và chọn kernel vừa đăng ký
hoặc interpreter của `ML-terrain`. Hoặc chạy `jupyter lab` từ root repository.
Notebook có thể mở từ thư mục con và tự tìm root bằng `AGENTS.md`, `configs/`,
`src/`; không chứa đường dẫn tuyệt đối cá nhân.

PyTorch/torchvision chưa nằm trong requirements chung. Người phụ trách CNN chọn
lệnh theo OS, CPU/CUDA từ [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/),
cài vào đúng env/kernel rồi ghi lại phiên bản và device. Không giả định nhóm có
cùng GPU. Requirements là khoảng phiên bản khởi điểm, chưa phải lockfile của một
pipeline đã train; mỗi lần chạy cần lưu phiên bản chính xác:

```bash
python -m pip freeze > results/environment.txt
```

File snapshot này nằm ngoài Git theo mặc định; đưa thông tin thư viện cần thiết
vào metadata của run. Chỉ kiểm tra scaffold thì cần `PyYAML` và `nbformat`, không
cần cài toàn bộ stack ML/Jupyter hoặc GPU:

```bash
python -m pip install "PyYAML>=6,<7" "nbformat>=5.10,<6"
python -m compileall src
python -m unittest discover -s tests -v
```

## 4. Chuẩn bị RUGD — chưa tải tự động

Tự lấy dataset theo hướng dẫn/điều kiện của RUGD khi bắt đầu nhiệm vụ dữ liệu.
Đặt dữ liệu gốc trong `data/raw/`, giữ cấu trúc RGB và annotation mask như bản
phân phối thực tế. Sau khi khảo sát, khai báo đường dẫn tương đối trong
`configs/dataset.yaml` ở `paths.rgb` và `paths.masks`; hiện để null để tránh
đoán tên thư mục hoặc taxonomy. `paths.*` được resolve từ project root.

`data/processed/` chứa patch/features/cache cục bộ. `data/splits/` chỉ lưu
manifest văn bản nhỏ, gồm scene/sequence ID, split, seed và phiên bản; manifest
patch sau đó cần patch_id, rgb_path, label, source_image, sequence_id, split,
purity, patch_size. Bảo đảm không có sequence liên quan xuất hiện ở nhiều tập.
Không commit ảnh/mask/array hoặc dữ liệu lớn. Kiểm tra duplicate/near-duplicate.

Trước khi xử lý thật, xác minh class mapping, dataset version, split identifier,
manifest, các chính sách ignored/unmapped/tie đang null và tỷ lệ split theo
số lượng scene thực có. Năm tên lớp dự kiến không phải RUGD ID đã kiểm chứng.
Test xử lý ảnh sau này phải dùng RGB/mask tổng hợp, gồm ca biên và dữ liệu lỗi.

## 5. Quy chuẩn notebook

Notebook điều phối module Python dùng chung, không sao chép toàn bộ thuật toán.
Markdown giải thích mục tiêu, nguyên lý, giả thuyết và nhận xét; code cell liền sau
thực hiện bước tương ứng. TODO hiện để trống có chủ ý, không chạy training.

Training có 16 bước: mục tiêu/lý thuyết → import/root → seed → YAML → load
train/validation → EDA → preprocessing/features → baseline → train → tuning →
validation → visualization → phân tích lỗi → chọn config → checkpoint/metadata
→ tổng kết. Giải thích riêng:

- KNN: `n_neighbors`, metric, weights, scaling, bias/variance và chi phí predict.
- SVM: kernel, `C`, `gamma`, margin/support vectors, underfit/overfit và fit time.
- RF: `n_estimators`, `max_depth`, `min_samples_split`, ensemble và giới hạn feature importance.
- CNN: kiến trúc, learning rate, batch size, epochs, optimizer, loss, learning curves/overfitting.

Inference có 12 bước: giới thiệu → import → root/checkpoint → metadata → load
model → ảnh mới → preprocessing/patch → features nếu cần → predict → hiển thị →
đo latency → phân tích. Không train lại, fit scaler hoặc tune trên test. Hiện
checkpoint thiếu sẽ được thông báo rõ và hướng dẫn hoàn thành notebook train.

Phần setup dùng pathlib và module từ root, ví dụ sau khi có `PROJECT_ROOT`:

```python
import yaml
from src.features import feature_extractor

with (PROJECT_ROOT / "configs/knn.yaml").open(encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
```

Seed chung đọc từ `dataset.yaml`; khi triển khai phải seed NumPy/PyTorch và ghi
điều kiện reproducibility. Feature config có thứ tự cố định; CNN normalization
và architecture còn TODO. Mỗi experiment có run ID duy nhất, config đầy đủ,
revision và phiên bản môi trường. Biểu đồ phải có trục/đơn vị/chú giải, chỉ dùng
số liệu thật; nhận xét nêu bằng chứng, lỗi và giới hạn thay vì khẳng định thắng.

Dùng **Restart Kernel and Run All** để phát hiện phụ thuộc cell ẩn. Trước commit,
xóa output không cần thiết bằng Clear All Outputs trong VS Code hoặc Jupyter;
review diff notebook, không lưu ảnh RUGD, secrets hoặc output lớn. Template hiện
có execution_count=null và outputs rỗng. Test offline thực thi các code cell theo
thứ tự trong namespace mới cho từng notebook; đây là kiểm tra Python scaffold,
không thay thế kiểm tra kernel/ML khi triển khai thuật toán.

## 6. Checkpoint, metadata và inference

Đường dẫn chuẩn dự kiến sau training:

```text
checkpoints/<model>/model.joblib    # knn, svm, random_forest: full fitted pipeline
checkpoints/cnn/model.pth          # PyTorch state_dict
checkpoints/<model>/metadata.json
```

Không có các model file này trong scaffold. Để lưu nhiều lần chạy, ưu tiên
`checkpoints/<model>/<run_id>/` cùng tên file như trên; chọn run ID tương ứng ở
notebook inference. Đường dẫn gốc vẫn dùng được cho một model bàn giao đơn lẻ.
Không tự lấy run mới nhất hoặc ghi đè run cũ.

Ví dụ dưới đây **chỉ minh họa sau khi đã triển khai và train thật**. Các biến
pipeline, model, architecture_config, normalization_config, class_mapping,
validation_metrics… do training tạo ra; không chạy chúng như scaffold.

```python
from pathlib import Path
from uuid import uuid4
import joblib

run_id = uuid4().hex
run_dir = PROJECT_ROOT / "checkpoints" / "knn" / run_id
run_dir.mkdir(parents=True, exist_ok=False)
joblib.dump(fitted_pipeline, run_dir / "model.joblib")  # Gồm scaler đã fit nếu dùng
loaded_pipeline = joblib.load(run_dir / "model.joblib")  # Artifact tin cậy
# Không gọi fit/fit_transform khi inference.
```

CNN (run directory riêng, tạo độc quyền tương tự):

```python
import torch
from src.models.cnn import build_cnn  # TODO: hàm này chưa được triển khai

torch.save(trained_model.state_dict(), run_dir / "model.pth")
restored = build_cnn(metadata["model_architecture"])
state = torch.load(run_dir / "model.pth", map_location="cpu", weights_only=True)
restored.load_state_dict(state)
restored.eval()
# Dùng đúng normalization trong metadata, không augmentation.
with torch.inference_mode():
    logits = restored(preprocessed_rgb_batch)
```

Metadata thực cần đủ thông tin sau (giá trị phải lấy từ run thật):

```python
import json
from datetime import datetime, timezone

metadata = {
    "model_name": model_name,
    "class_names": class_names,
    "class_to_index": class_mapping,
    "dataset_version": dataset_version,
    "split_identifier": split_identifier,
    "patch_size": patch_size,
    "feature_configuration": feature_configuration,  # null với CNN nếu không dùng
    "feature_order": feature_order,                   # null với CNN
    "preprocessing_configuration": preprocessing_configuration,
    "model_architecture": architecture_config,        # null với sklearn nếu không dùng
    "hyperparameters": hyperparameters,
    "seed": seed,
    "validation_metrics": validation_metrics,
    "training_timestamp": datetime.now(timezone.utc).isoformat(),
    "git_commit_sha": git_commit_sha,  # null nếu không có, ghi rõ lý do
    "library_versions": library_versions,
}
with (run_dir / "metadata.json").open("x", encoding="utf-8") as handle:
    json.dump(metadata, handle, ensure_ascii=False, indent=2)
```

`model_loader.py` sẽ kiểm tra metadata trước khi load, từ chối mismatch về model,
mapping, feature order, patch size, preprocessing, architecture hoặc phiên bản
không tương thích. CNN cần khôi phục đúng kiến trúc và normalization; sklearn
load toàn bộ fitted pipeline. `predictor.py` gọi chung preprocessing/features.
Hiện cả hai chỉ là docstring scaffold, chưa có hàm thực thi.

Sau khi train và có model+metadata thật, mở `src/inference/infer_<model>.ipynb`,
chọn run ID, ảnh mới và Run All. Thiếu checkpoint thì hoàn thành training trước.
Ảnh mới không cần mask để dự đoán; chấm điểm cần mask ground truth đã xác minh.
Latency dùng warmup, lặp nhiều lần và ghi patch/batch/device/hardware; tách thời
gian load, feature và predict, đồng bộ CUDA khi đo GPU.

## 7. Kết quả và thí nghiệm

Mỗi run dùng thư mục mới, tạo với `mkdir(..., exist_ok=False)`:

```text
results/metrics/<model>/<run_id>/   # metrics.json/CSV, config, nhận xét
results/figures/<run_id>/          # confusion matrix, tuning/ablation, CNN curves PNG
results/predictions/<run_id>/      # Summary dự đoán nhỏ CSV/JSON
```

Lưu hyperparameters, Accuracy, per-class Precision/Recall/F1, Macro-F1,
confusion matrix, training/inference time, feature ablation và nhận xét;
CNN thêm learning curves. So sánh model bằng cùng split/mapping và điều kiện
đo. Metadata ghi seed, split, phiên bản và Git SHA để tái lập. Không ghi đè cũ
âm thầm. K-Means không dùng nhãn khi clustering; ARI/NMI chỉ là phân tích post-hoc.

`.gitignore` cho phép config YAML, manifest văn bản, metadata.json an toàn,
metrics CSV/JSON và PNG trong `results/figures/` ở mọi run con. Raw/processed,
model weights, feature cache, log và artifact lớn bị chặn. Gitignore không thể
lọc theo dung lượng hoặc nội dung bí mật; chỉ stage tệp nhỏ đã review. Không
commit ảnh RUGD kể cả khi đặt trong thư mục figures; chia sẻ plot lớn ngoài Git.
Không dùng `git add -f` để vượt các quy tắc này.

## 8. Git workflow và review

Đọc `AGENTS.md` và skill phù hợp trước khi làm việc. Tạo branch theo nhiệm vụ:
`feat/data-preprocessing`, `feat/feature-extraction`, `feat/knn`, `feat/svm`,
`feat/random-forest`, `feat/cnn`, `feat/evaluation`.

Ví dụ sau khi đã bàn giao/review thay đổi hiện tại và working tree sạch:

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/knn
# Thực hiện nhiệm vụ, chạy checks rồi kiểm tra diff
git status --short
git diff
git add src/models/knn.py src/training/train_knn.ipynb src/inference/infer_knn.ipynb configs/knn.yaml
git diff --cached
git commit -m "feat: add KNN baseline"
git push -u origin feat/knn
```

Mở Pull Request vào main và nhờ Huy review trước khi merge. Không force push,
không tự sửa notebook người khác khi chưa trao đổi. Gặp conflict hoặc lỗi quyền
thì báo rõ, không xóa công việc của thành viên khác. Dữ liệu/checkpoint lớn có
hướng dẫn lấy từ kho ngoài Git. **Riêng thay đổi refactor hiện tại dừng để chủ
repo review trước commit và push.**

## 9. Kiểm tra và bước tiếp theo

```bash
python -m compileall src
python -m unittest discover -s tests -v
git diff --check
git status --short
```

Smoke tests kiểm tra import, cây thư mục, tất cả notebook bằng nbformat, YAML,
đường dẫn config, chạy cell scaffold theo thứ tự từ root/thư mục notebook, và
quy tắc gitignore cho artifact bị chặn cùng metadata/figure được giữ. Không cần
RUGD hoặc checkpoint thật. Đọc 7 skill trong `.agents/skills/` theo nhiệm vụ:
bootstrap, dữ liệu, feature, classical ML, CNN, evaluation và model-inference.

TODO: xác minh taxonomy/mapping/split/policies → triển khai preprocessing với
test RGB/mask tổng hợp → descriptors → baseline/tuning từng model → checkpoint
thật/inference → so sánh cuối cùng. Backend/frontend chưa thuộc giai đoạn này.
