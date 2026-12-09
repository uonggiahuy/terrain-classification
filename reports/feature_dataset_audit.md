# Feature dataset audit — 2026-11-28

Đã triển khai HSV/LBP/HOG và công cụ tái sử dụng CSV. Chỉ đọc dữ liệu nguồn,
đối chiếu 15 patch thật; không trích xuất hoặc convert toàn bộ dataset.

## Dữ liệu kiểm tra

- CSV: `data/datasets/features_hsv_lbp_hog-001.csv`, 2.720.972.767 bytes.
- Dataset: `data/datasets/rugd_data`, gồm manifest, patches, config và sequence split.
- Đọc CSV theo chunks 1024 dòng; không nạp toàn bộ ma trận feature vào RAM.
- 136.060 dòng CSV = 136.060 dòng manifest = 136.060 patch files thực tế.
- 1.831 cột = 9 metadata + 1.822 features. Header không trùng tên.
- Thứ tự kiểm tra đầy đủ: `hsv_h_00..15`, `hsv_s_00..15`, `hsv_v_00..15`,
  `lbp_00..09`, `hog_0000..1763`; không chỉ so sánh số chiều.
- Metadata gồm patch_path, split, sequence, frame, x, y, size, label, purity;
  đối chiếu toàn bộ CSV với manifest (numeric tolerance 1e-6 cho metadata).
- Không phát hiện NaN/Inf, float32 overflow, duplicate paths, duplicate rows
  hoặc exact duplicate feature vectors. Không thiếu/thừa patch so với manifest.
- Path khớp split/class/sequence/frame, size=64, purity nằm trong [0.8,1].
- Sequence và frame không xuất hiện ở nhiều split; manifest khớp
  `sequence_splits.csv`. Train có 12 sequence, val có 3, test có 3.

| Split | asphalt | dirt | grass | gravel | rock | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 4368 | 138 | 68118 | 19071 | 52 | 91747 |
| val | 1712 | 127 | 13172 | 2372 | 8499 | 25882 |
| test | 16 | 110 | 13809 | 4381 | 115 | 18431 |

Phân bố lớp lệch mạnh, đặc biệt rock train=52/val=8499 và asphalt test=16.
Không tự cân bằng, không thay split. Cần đọc per-class metrics cùng Macro-F1
khi đánh giá model; accuracy đơn lẻ có thể gây hiểu nhầm.

## Mapping và nguồn gốc

`config.json` của dataset ghi `rock` lấy từ `rock-bed`, các tên còn lại giữ nguyên;
seed=42, patch size=64, purity threshold=0.8. Dataset nguồn được ghi là
`WilliamBonilla62/RUGD`, revision `ee289541664a8346a869ef81eeca93a76f557120`.
Đây là thông tin đã ghi trong artifact cục bộ, không phải xác minh độc lập mask.

CSV lưu label dạng chuỗi, chưa có integer mapping. Shared
`configs/dataset.yaml` còn `class_mapping: null`; module đề xuất alphabetical
asphalt=0, dirt=1, grass=2, gravel=3, rock=4, ghi vào `class_mapping.json` khi
export. Nếu shared config đã có mapping hợp lệ thì ưu tiên nguyên mapping đó.
Không sửa shared dataset config hoặc suy đoán ID/màu mask gốc.

## Numerical equivalence thực tế

Tái sử dụng HSV/LBP từ cell 12 của notebook
`src/preprocessing/RUGD_Tuan1_Colab.ipynb`: Pillow HSV/L, công thức histogram,
uniform LBP và bỏ viền một pixel. Không chỉnh sửa notebook.

Không tìm thấy `rugd_features.py` trong repository. Cell 13 chỉ import module đó.
HOG được tái tạo bằng Pillow L → skimage HOG, orientations=9, cell=(8,8),
block=(2,2), L2-Hys, transform_sqrt=False, không visualization.

Chọn dòng đầu tiên của từng nhóm split/class: 15 ảnh thật, đủ 5 lớp × 3 split.
Đọc lại patch tương ứng và so sánh từng block HSV (48), LBP (10), HOG (1764),
cùng vector ghép 1822 chiều với các cột CSV có tên/thứ tự chính xác.

- `np.allclose(rtol=1e-5, atol=1e-7)`: **15/15 đạt**, cả từng block và toàn vector.
- Maximum absolute difference trên 15×1822 giá trị: **1.4810180637425674e-08**.
- Mean absolute difference trên 15×1822 giá trị: **2.0007878084974277e-09**.
- So sánh dùng CSV parse float64 với extractor float32; độ lệch nhỏ phù hợp với
  việc biểu diễn/ghi số thập phân trong CSV. Không thay đổi hoặc làm tròn CSV.

Chi tiết đường dẫn từng ảnh, max/mean/allclose của từng block và manifest SHA256:
[JSON audit](../results/metrics/features/csv-audit-001/audit.json).

Đạt equivalence **trên các mẫu đã kiểm tra**. Không khẳng định pipeline giống
mã nguồn gốc trên mọi ảnh. Cần file `rugd_features.py` gốc để xác minh provenance.
Không phát hiện leakage theo sequence/frame/exact vector; chưa kiểm tra toàn bộ
pixel hashes, near duplicates hoặc các recording liên quan nhưng khác tên.
Không xác minh lại mask hay decode toàn bộ patch để tìm ảnh hỏng.

## Thay đổi và kiểm tra

- `src/features/color_histogram.py`, `lbp.py`, `hog.py`: ba descriptor riêng.
- `src/features/feature_extractor.py`: API dùng chung, kiểm tra ảnh/config,
  batch nhỏ và CLI entrypoint; không resize ngầm, không xử lý BGR như RGB.
- `src/features/dataset_features.py`: audit chunks, đối chiếu samples, streaming
  NPY qua memmap, metadata/mapping và optional CSV export; giữ nguyên nguồn/split.
- `configs/features.yaml`: version, tham số và thứ tự/dimensions đã triển khai.
- `tests/test_features.py`: ảnh tổng hợp, interleaved splits, vector equivalence,
  CLI nhỏ, corrupt image/config, leakage/schema/nonfinite rejection, alignment;
  mock extractor để bảo đảm convert không tính lại feature.
- `tests/test_templates.py`: features config đã implemented; notebook nguồn Dũng
  được validate nbformat riêng, không thực thi các cell xử lý dataset trong CI.
- `tests/test_smoke.py`: cập nhật import contract và kiểm tra ignore cho dataset/feature CSV.
- `.gitignore`: loại toàn bộ local dataset CSV/manifest và feature output khỏi Git.
- `README.md`: API, audit, smoke/full convert, smoke/full extraction, load NPY và giới hạn.
- Báo cáo này và JSON audit: kết quả thực tế để review.

Môi trường kiểm tra: Python 3.11.18, NumPy 2.4.6, pandas 2.3.3, Pillow 12.3.0,
scikit-image 0.26.0, PyYAML 6.0.4, tqdm 4.70.1, nbformat 5.11.1.

Đã chạy `python -m unittest discover -s tests -v`: 11 tests pass. Đã compile
`src`/`tests`, parse YAML, validate notebook (gồm notebook nguồn), chạy tuần tự
các notebook scaffold trong namespace riêng, kiểm tra gitignore và
`git diff --check`. Synthetic conversion/CLI chỉ ghi trong thư mục tạm.
Không tạo NPY cho dataset thật, không training, không commit hoặc push.

Working tree ban đầu đã có thay đổi `requirements.txt`, notebook Dũng và dữ liệu
cục bộ; giữ nguyên các nội dung này. Branch vẫn là `main`; không thực hiện Git
mutation vì quy tắc repo yêu cầu authorization riêng cho Git actions.

TODO: nhận mã HOG gốc để xác minh provenance; nhóm thống nhất mapping integer
cho cả CNN và sklearn; chủ động chạy convert khi cần; review imbalance và
recording relationships trước khi chốt thí nghiệm. Lệnh đầy đủ ở mục 10 README.
