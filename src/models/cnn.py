"""Custom PyTorch CNN architecture and standardized patch predictor for RUGD terrain patches.

Import-safe: zero data loading, GPU initialization, or training side effects on import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from src.inference.patch_predictor import (
    BasePatchPredictor,
    ClassMappingContract,
    PredictionResult,
)


class TerrainCNN(nn.Module):
    """Configurable 3-block Convolutional Neural Network trained from scratch on 64x64 RGB patches.

    Baseline architecture (filters=(32, 64, 128), dropout=0.3, num_classes=5):
    - Input: (B, 3, 64, 64)
    - Block 1: Conv2d(3->32, k=3, p=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 32, 32, 32)
    - Block 2: Conv2d(32->64, k=3, p=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 64, 16, 16)
    - Block 3: Conv2d(64->128, k=3, p=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 128, 8, 8)
    - Global Average Pooling: AdaptiveAvgPool2d(1) -> (B, 128, 1, 1)
    - Flatten -> (B, 128) -> Dropout(0.3) -> Linear(128, 5) -> raw logits (B, 5)
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 5,
        filters: Sequence[int] = (32, 64, 128),
        dropout: float = 0.3,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        if input_channels <= 0:
            raise ValueError(f"input_channels must be positive, got {input_channels}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not filters or any(int(f) <= 0 for f in filters):
            raise ValueError(f"filters must be a non-empty sequence of positive ints, got {filters}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")

        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.filters = tuple(int(f) for f in filters)
        self.dropout_rate = float(dropout)
        self.image_size = int(image_size)

        blocks: list[nn.Sequential] = []
        in_ch = self.input_channels
        for out_ch in self.filters:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                )
            )
            in_ch = out_ch

        self.blocks = nn.ModuleList(blocks)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc = nn.Linear(self.filters[-1], self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits of shape (B, num_classes)."""
        for block in self.blocks:
            x = block(x)
        x = self.gap(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.fc(x)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture specification for checkpoint reconstruction."""
        return {
            "name": "custom_cnn",
            "input_channels": self.input_channels,
            "image_size": self.image_size,
            "num_classes": self.num_classes,
            "filters": list(self.filters),
            "dropout": self.dropout_rate,
        }

    def count_parameters(self) -> dict[str, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": int(total), "trainable_parameters": int(trainable)}

    def inspect_layer_shapes(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> list[dict[str, Any]]:
        """Trace tensor shapes through each stage without mutating training mode or gradients."""
        target_device = torch.device(device) if device is not None else next(self.parameters()).device
        was_training = self.training
        rows: list[dict[str, Any]] = []
        try:
            self.eval()
            with torch.inference_mode():
                x = torch.zeros(
                    batch_size, self.input_channels, self.image_size, self.image_size,
                    device=target_device,
                )
                rows.append({"stage": "Input", "output_shape": tuple(x.shape), "parameters": 0})
                for idx, block in enumerate(self.blocks, start=1):
                    x = block(x)
                    params = sum(p.numel() for p in block.parameters())
                    rows.append({"stage": f"Block {idx} (Conv-BN-ReLU-MaxPool)", "output_shape": tuple(x.shape), "parameters": int(params)})
                x = self.gap(x)
                rows.append({"stage": "GlobalAvgPool (AdaptiveAvgPool2d(1))", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.flatten(x)
                rows.append({"stage": "Flatten", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.dropout(x)
                rows.append({"stage": f"Dropout({self.dropout_rate})", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.fc(x)
                fc_params = sum(p.numel() for p in self.fc.parameters())
                rows.append({"stage": f"FullyConnected (Linear -> {self.num_classes} logits)", "output_shape": tuple(x.shape), "parameters": int(fc_params)})
        finally:
            self.train(was_training)
        return rows

    def extract_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Capture intermediate block activations via forward hooks (detached on CPU)."""
        activations: dict[str, torch.Tensor] = {}
        handles = []
        was_training = self.training
        try:
            self.eval()
            for idx, block in enumerate(self.blocks, start=1):
                key = f"block_{idx}"

                def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor, name: str = key) -> None:
                    activations[name] = out.detach().cpu()

                handles.append(block.register_forward_hook(_hook))
            with torch.inference_mode():
                _ = self.forward(x)
        finally:
            for handle in handles:
                handle.remove()
            self.train(was_training)
        return activations


def build_cnn(architecture_config: dict[str, Any]) -> TerrainCNN:
    """Reconstruct a TerrainCNN instance from saved checkpoint architecture metadata."""
    return TerrainCNN(
        input_channels=int(architecture_config.get("input_channels", 3)),
        num_classes=int(architecture_config.get("num_classes", 5)),
        filters=tuple(int(f) for f in architecture_config.get("filters", (32, 64, 128))),
        dropout=float(architecture_config.get("dropout", 0.3)),
        image_size=int(architecture_config.get("image_size", 64)),
    )


class CNNPatchPredictor(BasePatchPredictor):
    """Standardized 64x64 RGB patch predictor for trained Custom CNN checkpoints."""

    def __init__(
        self,
        model: TerrainCNN,
        class_mapping: dict[str, int],
        normalization: dict[str, Sequence[float]],
        device: torch.device | str = "cpu",
        image_size: int = 64,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.mapping = ClassMappingContract.from_class_to_index(class_mapping)
        self.image_size = int(image_size)
        mean = [float(v) for v in normalization["mean"]]
        std = [float(v) for v in normalization["std"]]
        if len(mean) != 3 or len(std) != 3 or any(s <= 0 for s in std):
            raise ValueError(f"Invalid RGB normalization stats: mean={mean}, std={std}")
        self.normalization = {"mean": mean, "std": std}
        self._transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def _validate_and_prepare(self, rgb_patch: Any) -> torch.Tensor:
        if isinstance(rgb_patch, Image.Image):
            arr = np.asarray(rgb_patch)
        else:
            arr = np.asarray(rgb_patch)
        expected = (self.image_size, self.image_size, 3)
        if arr.shape != expected or arr.dtype != np.uint8:
            raise ValueError(
                f"Expected RGB uint8 patch with shape {expected}, got shape={arr.shape}, dtype={arr.dtype}"
            )
        return self._transform(Image.fromarray(arr, mode="RGB"))

    def predict_patch(self, rgb_patch: Any) -> PredictionResult:
        """Predict terrain class and class-aligned softmax probabilities for one 64x64 RGB patch."""
        return self.predict_batch([rgb_patch])[0]

    def predict_batch(self, rgb_patches: Sequence[Any]) -> list[PredictionResult]:
        """Predict terrain classes and class-aligned softmax probabilities for a batch of 64x64 RGB patches."""
        if not rgb_patches:
            return []
        tensors = torch.stack([self._validate_and_prepare(p) for p in rgb_patches], dim=0).to(self.device)
        was_training = self.model.training
        try:
            self.model.eval()
            with torch.inference_mode():
                logits = self.model(tensors)
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        finally:
            self.model.train(was_training)

        results: list[PredictionResult] = []
        for row in probs:
            pred_idx = int(np.argmax(row))
            pred_class = self.mapping.index_to_class[pred_idx]
            prob_map = {
                name: float(row[self.mapping.class_to_index[name]])
                for name in self.mapping.class_names
            }
            results.append({
                "predicted_class": pred_class,
                "predicted_class_index": pred_idx,
                "confidence": float(row[pred_idx]),
                "probabilities": prob_map,
            })
        return results

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: torch.device | str = "cpu",
    ) -> CNNPatchPredictor:
        """Load a saved TerrainCNN checkpoint (.pth) into a ready-to-predict adapter."""
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        required = ("model_state_dict", "architecture_config", "class_mapping", "normalization")
        missing = [k for k in required if k not in ckpt]
        if missing:
            raise ValueError(f"Checkpoint missing required fields: {missing}")
        model = build_cnn(ckpt["architecture_config"])
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(
            model=model,
            class_mapping=ckpt["class_mapping"],
            normalization=ckpt["normalization"],
            device=device,
            image_size=int(ckpt["architecture_config"].get("image_size", 64)),
        )
