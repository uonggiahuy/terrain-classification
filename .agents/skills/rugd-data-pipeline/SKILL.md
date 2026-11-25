---
name: rugd-data-pipeline
description: Explore RUGD semantic segmentation images and masks, create scene-safe train-validation-test splits, extract patch labels, and audit dataset leakage. Use for dataset preparation and data-quality tasks.
---

# RUGD dataset and patches

## Workflow
1. Read the dataset's actual label mapping and file structure; do not assume RGB color values or class IDs. Document mapping from the original dataset taxonomy to the project's selected five terrain classes.
2. Align each RGB image with its segmentation mask and verify identical image size and scene identity. Assert on missing pairs and unexpected mask values.
3. Define scenes/sequences or closely related recording groups and split them first. Record source sequence IDs and seed in `data/splits/` (text manifests, not dataset bytes).
4. Cut corresponding RGB and mask patches together. Start with 64×64 and 128×128 as candidate sizes. Assign class by dominant mask pixels only when purity >= a configurable threshold (initially 0.80); otherwise discard or mark ambiguous.
5. Handle unexpected/unmapped labels conservatively. Decide whether purity denominator includes ignored pixels; document the decision and test edge cases.
6. Store a manifest with `patch_id`, `rgb_path`, `label`, `source_image`, `sequence_id`, `split`, `purity`, `patch_size` and reproducibility metadata.
7. Produce EDA counts per class and split, patch samples, class imbalance summary and duplicate/near-duplicate warnings. Avoid naive random patch-level splitting.
8. Unit-test mask-to-class behavior with synthetic masks including ties, ignored pixels, mixed patches, image boundaries and missing masks.

## Acceptance
Stable, reproducible class mapping, verified RGB-mask alignment, no overlap of source sequences between splits, and audited patch counts.

## Architecture integration
Use `src/preprocessing/dataset.py`, `split_dataset.py` and `patch_extraction.py`; keep analysis in `experiments/data_analysis.ipynb`. Read `configs/dataset.yaml` for shared seed, relative paths and scene split. Candidate names grass/dirt/gravel/rock/asphalt remain provisional until real taxonomy verification; never fill mask IDs by guesswork. Resolve null mapping, split identifier and label policies before processing. Manifests are small versioned text files in `data/splits/`; raw and processed bytes stay local. In scaffold tasks, leave TODOs and use no real dataset.
