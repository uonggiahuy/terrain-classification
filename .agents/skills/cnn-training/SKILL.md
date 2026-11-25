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
8. Expose a consistent prediction adapter returning class IDs, optionally probabilities and inference latency for Streamlit integration.
9. Evaluate the final checkpoint on the test set only after selecting settings with validation data.

## Acceptance
Baseline and tuning runs are reproducible and supported by plots and concise explanations of changes.
