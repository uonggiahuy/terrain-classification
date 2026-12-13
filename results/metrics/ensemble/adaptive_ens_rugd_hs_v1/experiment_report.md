# Báo cáo Thực nghiệm Chính thức: Adaptive Ensemble (`adaptive_ens_rugd_hs_v1`)

- **Thời gian chạy:** `2026-12-13T17:19:38.036704+00:00` (Tổng thời gian: `199.60s`)
- **Phần cứng:** GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, CPU `20` cores, Python `3.11.18`
- **Phạm vi dữ liệu:** Toàn bộ `32,940` patches Validation của `rugd_hard_surface_data` (**tập Test hoàn toàn bị khóa, không truy cập**).

## 1. Tái lập Base Models trên toàn bộ Validation (32,940 mẫu)

| Model | Accuracy | Macro-F1 | Balanced Acc | HS Precision | HS Recall | HS F1 | Gravel -> HS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn_exp06` | 93.9375% | 90.3032% | 90.4431% | 88.2512% | 87.4464% | 87.8469% | 217 |
| `random_forest` | 91.9156% | 88.9182% | 89.0052% | 93.6766% | 89.8069% | 91.7009% | 85 |
| `svm_raw_predict` | 88.8373% | 84.4340% | 83.8265% | 91.1285% | 74.9464% | 82.2490% | 115 |
| `svm_margin_argmax` | 88.8373% | 84.4340% | 83.8265% | 91.1285% | 74.9464% | 82.2490% | 115 |
| `knn` | 88.1906% | 82.0206% | 79.0912% | 93.6416% | 78.2189% | 85.2382% | 28 |

> Ghi chú SVM: `predict()` gốc vs `argmax(decision_function)` trùng khớp `100.0000%`.

## 2. Phân tích Bổ trợ (Model Complementarity — Toàn bộ 32,940 mẫu Val)

- **Oracle Accuracy:** `97.1949%`
- **CNN sai tổng cộng:** `1997` mẫu — trong đó RF sửa đúng `771`, SVM sửa đúng `566`, KNN sửa đúng `608`, ít nhất 1 mô hình phụ sửa đúng `1073`.
- **Cả 4 mô hình cùng sai:** `924` (`2.81%`).
- **217 lỗi Gravel -> Hard Surface của CNN:** RF sửa `101`, SVM sửa `35`, KNN sửa `3`, ít nhất 1 mô hình phụ sửa `106`.
- **CNN Confidence mean/median (đúng vs sai):** đúng `0.9717`/`0.9989`, sai `0.7561`/`0.7738`.

## 3. Phân chia Validation Subsets & Probability Calibration

- **Chiến lược chia:** `contiguous_temporal_frame_block_per_sequence` (20 khối frame liên tục/sequence, 0 frame trùng lặp).
  - `calibration`: `N=10396` | classes=`{'grass': 7138, 'gravel': 1216, 'hard_surface': 601, 'mulch': 1441}`
  - `tuning`: `N=13224` | classes=`{'grass': 8372, 'gravel': 1430, 'hard_surface': 694, 'mulch': 2728}`
  - `eval`: `N=9320` | classes=`{'grass': 4953, 'gravel': 1434, 'hard_surface': 569, 'mulch': 2364}`

| Model | Calibration Method | NLL Before (Eval) | NLL After (Eval) | ECE Before (Eval) | ECE After (Eval) |
|---|---|---:|---:|---:|---:|
| `CNN` | `temperature_scaling` | 0.2825 | 0.2633 | 0.0321 | 0.0093 |
| `SVM` | `multinomial_logistic` | 0.4654 | 0.4224 | 0.1073 | 0.0382 |
| `RF` | `ovr_isotonic` | 0.4844 | 0.3819 | 0.1895 | 0.0208 |
| `KNN` | `ovr_isotonic` | 2.2984 | 0.6355 | 0.0770 | 0.0773 |

## 4. Tối ưu Trọng số Weighted Soft Voting (Tuning Subset)

| Rank | w_cnn | w_knn | w_svm | w_rf | Macro-F1 | Accuracy | HS Precision | HS Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.41 | 0.00 | 0.48 | 0.11 | 93.3221% | 95.1754% | 96.8701% | 89.1931% |
| 2 | 0.41 | 0.00 | 0.50 | 0.09 | 93.3181% | 95.1452% | 96.7290% | 89.4813% |
| 3 | 0.42 | 0.00 | 0.48 | 0.10 | 93.3148% | 95.2057% | 96.4230% | 89.3372% |
| 4 | 0.40 | 0.00 | 0.50 | 0.10 | 93.3115% | 95.1301% | 96.7290% | 89.4813% |
| 5 | 0.40 | 0.00 | 0.53 | 0.07 | 93.3110% | 95.1149% | 96.4451% | 89.9135% |
| 6 | 0.41 | 0.00 | 0.47 | 0.12 | 93.2969% | 95.1679% | 96.8652% | 89.0490% |
| 7 | 0.38 | 0.00 | 0.53 | 0.09 | 93.2913% | 95.0620% | 96.5997% | 90.0576% |
| 8 | 0.40 | 0.00 | 0.54 | 0.06 | 93.2881% | 95.0696% | 96.3077% | 90.2017% |
| 9 | 0.42 | 0.00 | 0.49 | 0.09 | 93.2855% | 95.1830% | 96.4230% | 89.3372% |
| 10 | 0.40 | 0.00 | 0.52 | 0.08 | 93.2847% | 95.0998% | 96.5839% | 89.6254% |

- **Equal Soft Voting (0.25 mỗi mô hình):** Macro-F1 = `91.0492%`, HS Precision = `98.2394%`.
- **Best without KNN (`w_knn=0`):** `{'cnn': 0.41, 'knn': 0.0, 'svm': 0.48, 'rf': 0.11}` -> Macro-F1 = `93.3221%`, HS Precision = `96.8701%`.

## 5. So sánh trên Held-out Ensemble Evaluation Subset (N = 9,320)

| Method | Accuracy | Macro-F1 | Balanced Acc | HS Precision | HS Recall | HS F1 | Early Exit | Avg Models | Net Fix | Gravel->HS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_knn` | 82.51% | 74.95% | 71.73% | 91.08% | 66.43% | 76.83% | 0.0% | 1.00 | -738 | 22 |
| `base_svm` | 85.47% | 80.51% | 78.82% | 83.37% | 71.35% | 76.89% | 0.0% | 1.00 | -462 | 75 |
| `base_rf` | 87.73% | 84.99% | 85.08% | 88.03% | 91.74% | 89.85% | 0.0% | 1.00 | -252 | 65 |
| `base_cnn` | 90.43% | 85.55% | 85.67% | 75.70% | 81.02% | 78.27% | 100.0% | 1.00 | 0 | 148 |
| `ENS01_full_weighted_soft_voting` | 89.86% | 87.21% | 86.33% | 85.81% | 91.39% | 88.51% | 0.0% | 3.00 | -53 | 85 |
| `ENS02_fixed_accuracy_oriented` | 89.87% | 87.22% | 86.34% | 85.81% | 91.39% | 88.51% | 50.0% | 2.00 | -52 | 85 |
| `ENS03_class_accuracy_oriented` | 90.55% | 87.59% | 87.04% | 85.20% | 92.09% | 88.51% | 84.5% | 1.31 | 11 | 91 |
| `ENS02_fixed_balanced` | 90.18% | 87.44% | 86.79% | 84.74% | 91.74% | 88.10% | 78.3% | 1.43 | -23 | 93 |
| `ENS03_class_balanced` | 90.84% | 87.84% | 87.36% | 84.33% | 91.74% | 87.88% | 92.7% | 1.15 | 38 | 97 |
| `ENS02_fixed_efficiency_oriented` | 90.36% | 87.57% | 87.07% | 84.06% | 91.74% | 87.73% | 82.5% | 1.35 | -6 | 99 |
| `ENS03_class_efficiency_oriented` | 90.85% | 87.48% | 87.43% | 81.09% | 91.92% | 86.16% | 94.2% | 1.12 | 39 | 122 |
| `ENS04_fixed_balanced_no_calibration` | 90.99% | 87.22% | 87.37% | 80.19% | 86.82% | 83.38% | 84.7% | 1.31 | 52 | 121 |
| `ENS04_class_balanced_no_calibration` | 90.68% | 86.47% | 86.23% | 79.97% | 83.48% | 81.69% | 95.2% | 1.10 | 23 | 119 |

## 6. Benchmark Inference Thực tế (Live Patches, KHÔNG dùng Prediction Cache)

| Batch Size | Method | E2E Mean (ms) | E2E P95 (ms) | Throughput (patch/s) | Model-only Mean (ms) | Actual EE Rate | Avg Active Models |
|---|---|---:|---:|---:|---:|---:|---:|
| batch_size_1 | `base_cnn` | 0.66 | 0.84 | 1523.0 | 0.51 | 0.0% | 1.00 |
| batch_size_1 | `base_knn` | 136.39 | 156.54 | 7.3 | 134.10 | 0.0% | 1.00 |
| batch_size_1 | `base_svm` | 15.46 | 24.03 | 64.7 | 12.00 | 0.0% | 1.00 |
| batch_size_1 | `base_rf` | 12.41 | 12.96 | 80.6 | 10.84 | 0.0% | 1.00 |
| batch_size_1 | `ENS01_full_weighted_soft_voting` | 33.88 | 47.72 | 29.5 | 31.17 | 0.0% | 3.00 |
| batch_size_1 | `ENS02_fixed_accuracy_oriented` | 19.56 | 45.94 | 51.1 | 17.86 | 53.9% | 1.92 |
| batch_size_1 | `ENS03_class_accuracy_oriented` | 8.03 | 42.39 | 124.6 | 7.44 | 84.0% | 1.32 |
| batch_size_1 | `ENS02_fixed_balanced` | 8.73 | 37.34 | 114.6 | 8.16 | 77.3% | 1.45 |
| batch_size_1 | `ENS03_class_balanced` | 3.67 | 30.16 | 272.8 | 3.47 | 91.8% | 1.16 |
| batch_size_1 | `ENS02_fixed_efficiency_oriented` | 8.55 | 43.43 | 117.0 | 8.13 | 81.2% | 1.38 |
| batch_size_1 | `ENS03_class_efficiency_oriented` | 3.33 | 29.38 | 300.3 | 3.19 | 94.5% | 1.11 |
| batch_size_64 | `base_cnn` | 9.78 | 10.20 | 6543.4 | 5.89 | 0.0% | 1.00 |
| batch_size_64 | `base_knn` | 297.23 | 327.99 | 215.3 | 199.84 | 0.0% | 1.00 |
| batch_size_64 | `base_svm` | 148.73 | 208.56 | 430.3 | 31.86 | 0.0% | 1.00 |
| batch_size_64 | `base_rf` | 103.44 | 112.85 | 618.7 | 14.90 | 0.0% | 1.00 |
| batch_size_64 | `ENS01_full_weighted_soft_voting` | 198.17 | 322.89 | 323.0 | 87.98 | 0.0% | 3.00 |
| batch_size_64 | `ENS02_fixed_accuracy_oriented` | 118.97 | 189.72 | 537.9 | 56.27 | 51.0% | 1.98 |
| batch_size_64 | `ENS03_class_accuracy_oriented` | 74.58 | 101.38 | 858.2 | 46.56 | 82.6% | 1.35 |
| batch_size_64 | `ENS02_fixed_balanced` | 99.98 | 195.10 | 640.1 | 69.93 | 76.8% | 1.46 |
| batch_size_64 | `ENS03_class_balanced` | 64.19 | 105.07 | 997.1 | 52.79 | 94.1% | 1.12 |
| batch_size_64 | `ENS02_fixed_efficiency_oriented` | 103.40 | 282.41 | 619.0 | 75.98 | 81.8% | 1.36 |
| batch_size_64 | `ENS03_class_efficiency_oriented` | 39.42 | 52.26 | 1623.7 | 33.81 | 95.5% | 1.09 |

## 7. Checkpoint ứng viên & Biểu đồ đã lưu

- Candidate `ENS01_full_weighted_soft_voting`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS01_full_weighted_soft_voting/ensemble_config.json`
- Candidate `ENS02_fixed_accuracy_oriented`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS02_fixed_accuracy_oriented/ensemble_config.json`
- Candidate `ENS03_class_accuracy_oriented`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS03_class_accuracy_oriented/ensemble_config.json`
- Candidate `ENS02_fixed_balanced`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS02_fixed_balanced/ensemble_config.json`
- Candidate `ENS03_class_balanced`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS03_class_balanced/ensemble_config.json`
- Candidate `ENS02_fixed_efficiency_oriented`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS02_fixed_efficiency_oriented/ensemble_config.json`
- Candidate `ENS03_class_efficiency_oriented`: `checkpoints/ensemble/adaptive_ens_rugd_hs_v1/ENS03_class_efficiency_oriented/ensemble_config.json`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/model_comparison_accuracy_macro_f1.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/per_class_f1_comparison.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/ensemble_confusion_matrices.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/error_correction_analysis.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/model_activation_rate.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/reliability_diagrams_before_after.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/cnn_confidence_histogram.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/threshold_vs_macro_f1.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/threshold_vs_early_exit_rate.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/threshold_vs_hard_surface_precision_recall.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/macro_f1_vs_inference_cost.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/pareto_frontier.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/latency_comparison.png`
- Figure: `results/figures/ensemble_adaptive_ens_rugd_hs_v1/macro_f1_vs_latency.png`
