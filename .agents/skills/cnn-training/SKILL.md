---
name: cnn-training
description: Implement and train a supervised Custom PyTorch CNN on 64x64 RUGD RGB patches (Full and Reduced manifests) in local Jupyter Notebooks. Use for CNN modeling, training, tuning, and checkpointing.
---

# Custom CNN Training — Huy

## Core Specifications
- **Input:** 64×64 RGB image patches (`input_channels=3`, `image_size=64`), 5 terrain classes (`grass`, `dirt`, `gravel`, `rock`, `asphalt`) mapped via `configs/dataset.yaml`.
- **Architecture:** Custom PyTorch CNN (`src/models/cnn.py`) starting from the baseline in `configs/cnn.yaml` (`filters: [32, 64, 128]`, `dropout: 0.3`). **Do NOT** use pretrained models (e.g., ResNet/EfficientNet) as the default baseline.
- **Entrypoint:** Local Jupyter Notebook `src/training/train_cnn.ipynb` (no Google Colab dependency; no `train_cnn.py` replacement). Use CUDA (`torch.cuda.is_available()`) when available, with deterministic seed from `configs/dataset.yaml`.
- **Single Config Source:** `train_cnn.ipynb` must read `configs/cnn.yaml` and support centralized overrides in one config cell without creating conflicting duplicate hyperparameter sets.

## Dataset Variants & Leakage-Free Loading
- Implement a Custom PyTorch `Dataset` reading `patch_path`, `label`, and `split` from `data/datasets/results_CNN/rugd_cnn_output/`:
  - `manifest_full.csv` (`variant: full`) — full training set.
  - `manifest_reduced.csv` (`variant: reduced`) — undersampled training set with identical Validation and Test.
- **Strictly Forbidden:** Do NOT use `ImageFolder`, do NOT use `random_split`, and do NOT infer split from the folder name in `patch_path`.
- Apply data augmentation (`use_augmentation`) ONLY on the `train` split; Validation and Test receive deterministic RGB resize/normalization only.
- Class imbalance handling (`use_weighted_loss`, `use_weighted_sampler`) is controlled via config and evaluated honestly against baseline on Validation.

## Training, Evaluation & Checkpointing
- Baseline defaults: `epochs: 30`, `batch_size: 64`, `learning_rate: 0.001`, `optimizer: adam`, `loss: cross_entropy`, `early_stopping_patience: 7`, `selection_metric: macro_f1`.
- Track train/val loss, train/val Macro-F1, training time, and learning curves; save best model weights (`state_dict`) to `checkpoints/cnn/<experiment_id>/model.pth` and full `metadata.json` (architecture, exact normalization mean/std, class mapping, dataset variant, split ID `rugd_seq_split_v2`, seed, validation metrics, Git SHA, package versions).
- Evaluate on Test only once after selecting hyperparameters on Validation. Expose a standard prediction adapter compatible with `src/inference/patch_predictor.py` (`eval()` + `torch.inference_mode()`).
