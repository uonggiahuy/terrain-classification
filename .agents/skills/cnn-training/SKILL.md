---
name: cnn-training
description: Implement and train a supervised PyTorch CNN baseline for RUGD terrain RGB patches, tune learning parameters, and compare fairly with classical ML. Use for neural-network coding, training, and debugging.
---

# CNN training — Huy

1. Use the same patch labels and group-separated train/validation/test manifest as classical ML. Do not bypass the split with random image folder sampling.
2. Establish a small, readable CNN baseline; describe convolution, activation, pooling, fully connected head, output logits and cross entropy.
3. Create reproducible RGB transforms (resize, normalize); augment *training* only, avoid augmentations that misrepresent terrain class.
4. Track seeds, library versions, device, epoch, batch size, learning rate, optimizer, scheduler, architecture and data split.
5. Tune a small, bounded experiment grid on learning rate and batch size, then at most one architecture comparison. Monitor train and validation loss and Macro-F1, not training accuracy alone.
6. Watch for overfitting, rare classes and class imbalance. Use class weighting/sampling only after documenting effect and avoiding validation leakage.
7. Save the best checkpoint and preprocessing config, but exclude weights from Git by default. Support CPU smoke tests with tiny synthetic tensors.
8. Expose a consistent prediction adapter returning class IDs, optionally probabilities and inference latency for shared inference integration; application development is reserved for a later task.
9. Evaluate the final checkpoint on the test set only after selecting settings with validation data.

## Acceptance
Baseline and tuning runs are reproducible and supported by plots and concise explanations of changes.

## Notebooks and artifact contract
Use `src/models/cnn.py`, `configs/cnn.yaml`, `src/training/train_cnn.ipynb`, and `src/inference/infer_cnn.ipynb`. Read shared seed/split/mapping from dataset.yaml; complete architecture and normalization config before training. Keep theory, baseline, bounded tuning, validation learning curves/overfitting and error analysis explicit in the 16-step training notebook.
Save PyTorch state_dict to `checkpoints/cnn/<run_id>/model.pth` plus metadata.json describing exact architecture, normalization and all README metadata fields. Never create fake checkpoints; keep weights outside Git. Use unique run folders, record validation metrics and real curves in results, and share retrieval/reproduction instructions. Inference rebuilds the same architecture, loads state_dict, calls eval() and inference_mode(); use model-inference for this workflow. CPU/CUDA installation is platform-specific; no application framework is part of scaffold work.
