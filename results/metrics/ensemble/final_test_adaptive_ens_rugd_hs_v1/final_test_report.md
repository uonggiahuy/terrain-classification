# Final Test Evaluation Report (`final_test_adaptive_ens_rugd_hs_v1`)

- **Timestamp:** `2026-12-13T18:06:58.398410+00:00` (Runtime: `161.97s`)
- **Test Set:** `N = 37,809` patches (`grass: 19,719`, `gravel: 9,010`, `hard_surface: 1,364` [asphalt=1,363, concrete=1], `mulch: 7,716`)
- **Locked Ensemble:** `checkpoints/ensemble/final_test_adaptive_ens_rugd_hs_v1` (`weights={'cnn': 0.41, 'knn': 0.0, 'svm': 0.48, 'rf': 0.11}`, `thresholds={'grass': 0.5, 'gravel': 0.8, 'hard_surface': 0.8, 'mulch': 0.5}`, `T=1.3414918799959246`)
- **Provenance Disclosure:** SVM and Random Forest previously recorded standalone Test metrics inside their checkpoint metadata.json during teammate component experiments. Custom CNN EXP03, MSR-TerrainCNN EXP06, and all Ensemble weights, calibrators, and confidence thresholds were selected strictly on Validation without peeking at Test.

## 1. Unified Test Set Performance (`N = 37,809`)

| Model | Accuracy | Macro-F1 | Balanced Acc | HS Precision | HS Recall | HS F1 | HS Patch-IoU | E2E Latency bs=1 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `TEST01_KNN` | 94.54% | 91.76% | 89.75% | 99.61% | 75.00% | 85.57% | 74.78% | 140.05 |
| `TEST02_SVM` | 93.87% | 91.41% | 90.00% | 98.16% | 78.23% | 87.07% | 77.10% | 13.01 |
| `TEST03_RandomForest` | 93.86% | 90.93% | 89.29% | 97.15% | 75.00% | 84.65% | 73.39% | 12.56 |
| `TEST04_CustomCNN_EXP03` | 93.95% | 87.84% | 84.89% | 95.71% | 57.26% | 71.65% | 55.83% | 0.52 |
| `TEST05_MSRTerrainCNN_EXP06` | 94.95% | 91.39% | 89.23% | 95.56% | 72.58% | 82.50% | 70.21% | 0.62 |
| `TEST06_ENS01_FullWeightedSoftVoting` | 94.80% | 92.26% | 90.52% | 97.05% | 79.47% | 87.38% | 77.59% | 37.34 |
| `TEST07_ENS02_FixedBalanced` | 95.16% | 92.70% | 90.94% | 97.23% | 79.69% | 87.59% | 77.92% | 4.69 |
| `TEST08_ENS03_ClassBalanced_FINAL` | 94.99% | 92.52% | 90.63% | 97.31% | 79.62% | 87.58% | 77.91% | 2.22 |
| `TEST09_ENS04_ClassBalanced_NoCal` | 95.06% | 92.15% | 90.03% | 98.01% | 75.88% | 85.54% | 74.73% | — |

## 2. Critical Terrain Confusion Errors (`N = 37,809`)

| Model | Gravel->HS | Grass->HS | Mulch->HS | Total False HS | HS->Gravel | HS->Grass | Gravel->Mulch |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TEST01_KNN` | 3 | 1 | 0 | 4 | 326 | 13 | 510 |
| `TEST02_SVM` | 16 | 4 | 0 | 20 | 252 | 15 | 738 |
| `TEST03_RandomForest` | 23 | 7 | 0 | 30 | 272 | 63 | 631 |
| `TEST04_CustomCNN_EXP03` | 35 | 0 | 0 | 35 | 555 | 20 | 755 |
| `TEST05_MSRTerrainCNN_EXP06` | 46 | 0 | 0 | 46 | 208 | 21 | 459 |
| `TEST06_ENS01_FullWeightedSoftVoting` | 33 | 0 | 0 | 33 | 195 | 74 | 723 |
| `TEST07_ENS02_FixedBalanced` | 31 | 0 | 0 | 31 | 197 | 69 | 598 |
| `TEST08_ENS03_ClassBalanced_FINAL` | 30 | 0 | 0 | 30 | 200 | 67 | 619 |
| `TEST09_ENS04_ClassBalanced_NoCal` | 21 | 0 | 0 | 21 | 250 | 19 | 511 |

## 3. Adaptive Ensemble Metrics

| Method | Early Exit Rate | Fallback Rate | EE Acc | FB Acc (Before->After) | Avg Active Models | CNN Fixed / Broken / Net |
|---|---:|---:|---:|---:|---:|---:|
| `TEST06_ENS01_FullWeightedSoftVoting` | 0.00% | 100.00% | — | 94.95%->94.80% | 3.0000 | +595 / -653 / -58 |
| `TEST07_ENS02_FixedBalanced` | 88.18% | 11.82% | 98.54% | 68.20%->69.99% | 1.2363 | +573 / -493 / +80 |
| `TEST08_ENS03_ClassBalanced_FINAL` | 96.13% | 3.87% | 96.40% | 59.03%->60.05% | 1.0773 | +309 / -294 / +15 |
| `TEST09_ENS04_ClassBalanced_NoCal` | 97.06% | 2.94% | 96.13% | 56.17%->59.95% | 1.0588 | +148 / -106 / +42 |

## 4. Calibration Evaluation on Test Set

| Model | Method | NLL Before -> After | ECE Before -> After | Brier Before -> After |
|---|---|---:|---:|---:|
| `CNN` | `temperature_scaling` | 0.1618 -> 0.1511 | 0.0145 -> 0.0049 | 0.0768 -> 0.0757 |
| `SVM` | `multinomial_logistic` | 0.2576 -> 0.2712 | 0.1029 -> 0.0164 | 0.1160 -> 0.1269 |
| `RF` | `ovr_isotonic` | 0.3264 -> 0.1905 | 0.1720 -> 0.0163 | 0.1409 -> 0.0929 |
| `KNN` | `ovr_isotonic` | 0.4567 -> 0.2229 | 0.0096 -> 0.0254 | 0.0857 -> 0.0946 |

## 5. Per-Sequence Summary (Selected Methods)

| Sequence (N) | Method | Acc | Macro-F1 (present) | HS P / R / F1 | Gravel->HS | EE Rate |
|---|---|---:|---:|---|---:|---:|
| `trail-11` (10427) | `TEST03_RandomForest` | 93.88% | 51.82% | 0.0% / 0.0% / 0.0% | 23 | 0.0% |
| `trail-11` (10427) | `TEST04_CustomCNN_EXP03` | 96.29% | 55.37% | 0.0% / 0.0% / 0.0% | 35 | 100.0% |
| `trail-11` (10427) | `TEST05_MSRTerrainCNN_EXP06` | 96.14% | 56.02% | 0.0% / 0.0% / 0.0% | 45 | 100.0% |
| `trail-11` (10427) | `TEST06_ENS01_FullWeightedSoftVoting` | 95.95% | 54.71% | 0.0% / 0.0% / 0.0% | 33 | 0.0% |
| `trail-11` (10427) | `TEST08_ENS03_ClassBalanced_FINAL` | 96.26% | 55.56% | 0.0% / 0.0% / 0.0% | 30 | 97.4% |
| `trail-3` (14947) | `TEST03_RandomForest` | 95.45% | 93.82% | 100.0% / 75.9% / 86.3% | 0 | 0.0% |
| `trail-3` (14947) | `TEST04_CustomCNN_EXP03` | 93.66% | 89.68% | 100.0% / 58.0% / 73.4% | 0 | 100.0% |
| `trail-3` (14947) | `TEST05_MSRTerrainCNN_EXP06` | 95.83% | 93.65% | 100.0% / 73.5% / 84.7% | 0 | 100.0% |
| `trail-3` (14947) | `TEST06_ENS01_FullWeightedSoftVoting` | 96.36% | 95.07% | 100.0% / 80.5% / 89.2% | 0 | 0.0% |
| `trail-3` (14947) | `TEST08_ENS03_ClassBalanced_FINAL` | 96.55% | 95.26% | 100.0% / 80.6% / 89.3% | 0 | 94.6% |
| `trail-6` (10910) | `TEST03_RandomForest` | 91.55% | 67.93% | N/A / 0.0% / 0.0% | 0 | 0.0% |
| `trail-6` (10910) | `TEST04_CustomCNN_EXP03` | 91.69% | 68.04% | N/A / 0.0% / 0.0% | 0 | 100.0% |
| `trail-6` (10910) | `TEST05_MSRTerrainCNN_EXP06` | 92.29% | 68.94% | 0.0% / 0.0% / 0.0% | 1 | 100.0% |
| `trail-6` (10910) | `TEST06_ENS01_FullWeightedSoftVoting` | 91.04% | 67.43% | N/A / 0.0% / 0.0% | 0 | 0.0% |
| `trail-6` (10910) | `TEST08_ENS03_ClassBalanced_FINAL` | 91.26% | 67.92% | N/A / 0.0% / 0.0% | 0 | 96.7% |
| `trail-9` (1525) | `TEST03_RandomForest` | 94.75% | 93.25% | N/A / N/A / N/A | 0 | 0.0% |
| `trail-9` (1525) | `TEST04_CustomCNN_EXP03` | 96.92% | 95.58% | N/A / N/A / N/A | 0 | 100.0% |
| `trail-9` (1525) | `TEST05_MSRTerrainCNN_EXP06` | 97.18% | 95.97% | N/A / N/A / N/A | 0 | 100.0% |
| `trail-9` (1525) | `TEST06_ENS01_FullWeightedSoftVoting` | 98.49% | 97.49% | N/A / N/A / N/A | 0 | 0.0% |
| `trail-9` (1525) | `TEST08_ENS03_ClassBalanced_FINAL` | 97.77% | 97.38% | N/A / N/A / N/A | 0 | 98.7% |

## 6. Figures

- `results/figures/final_test_adaptive_ens_rugd_hs_v1/01_test_accuracy_and_macro_f1_comparison.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/02_test_per_class_f1_comparison.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/03_test_confusion_matrices_grid.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/04_test_hard_surface_precision_recall_f1_iou.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/05_test_latency_comparison_bs1_bs64.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/06_test_error_correction_analysis.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/07_test_model_activation_rates.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/08_test_per_sequence_performance.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/09_test_reliability_diagrams_and_confidence.png`
- `results/figures/final_test_adaptive_ens_rugd_hs_v1/10_test_custom_cnn_exp03_vs_msr_terrain_cnn_exp06.png`
