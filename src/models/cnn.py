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

    Baseline architecture (filters=(32, 64, 128), dropout=0.3, num_classes=4):
    - Input: (B, 3, 64, 64)
    - Block 1: Conv2d(3->32, k=3, p=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 32, 32, 32)
    - Block 2: Conv2d(32->64, k=3, p=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 64, 16, 16)
    - Block 3: Conv2d(64->128, k=3, p=1) + BatchNorm2d + ReLU + MaxPool2d(2) -> (B, 128, 8, 8)
    - Global Average Pooling: AdaptiveAvgPool2d(1) -> (B, 128, 1, 1)
    - Flatten -> (B, 128) -> Dropout(0.3) -> Linear(128, 4) -> raw logits (B, 4)
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 4,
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
        """Return total, trainable, and non-trainable parameter counts directly from PyTorch."""
        return _count_model_parameters(self)

    def get_last_conv_module(self) -> nn.Module:
        """Return the final Conv2d layer for Grad-CAM and spatial attribution."""
        return self.blocks[-1][0]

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
        return _capture_module_activations(
            self,
            [(f"block_{idx}", block) for idx, block in enumerate(self.blocks, start=1)],
            x,
        )


def _count_model_parameters(module: nn.Module) -> dict[str, int]:
    """Count total, trainable, and non-trainable parameters directly from PyTorch tensors."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "non_trainable_parameters": int(total - trainable),
    }


def _capture_module_activations(
    model: nn.Module,
    targets: Sequence[tuple[str, nn.Module]],
    x: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Capture intermediate module outputs via forward hooks without mutating training mode."""
    activations: dict[str, torch.Tensor] = {}
    handles = []
    was_training = model.training
    target_device = next(model.parameters()).device
    try:
        model.eval()
        for name, mod in targets:
            def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor, key: str = name) -> None:
                activations[key] = out.detach().cpu()

            handles.append(mod.register_forward_hook(_hook))
        with torch.inference_mode():
            _ = model(x.to(target_device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return activations


class MultiScaleStem(nn.Module):
    """Parallel multi-scale convolutional stem (3x3, 5x5, 7x7) for terrain texture analysis.

    Terrain patches at 64x64 exhibit visual cues across multiple spatial scales:
    - 3x3 kernels capture fine micro-texture such as grass blade edges, sand/asphalt
      grit, and sharp boundaries between small gravel grains.
    - 5x5 kernels capture medium-scale structural patterns such as coarse pebbles,
      scattered mulch wood chips, and surface cracks.
    - 7x7 kernels capture broader macro-homogeneity, distinguishing smooth, uniform
      hard_surface regions (asphalt/concrete) from heterogeneous gravel or mulch beds.

    All three branches preserve spatial resolution (stride=1, padding=k//2, bias=False)
    before channel concatenation, followed by shared BatchNorm2d, ReLU, and optional
    2x2 MaxPool2d.
    """

    def __init__(
        self,
        in_channels: int = 3,
        branch_channels: Sequence[int] = (16, 8, 8),
        use_pool: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if len(branch_channels) != 3 or any(int(c) <= 0 for c in branch_channels):
            raise ValueError(
                f"branch_channels must contain 3 positive ints for (3x3, 5x5, 7x7), got {branch_channels}"
            )
        c3, c5, c7 = (int(c) for c in branch_channels)
        self.in_channels = int(in_channels)
        self.branch_channels = (c3, c5, c7)
        self.out_channels = c3 + c5 + c7
        self.use_pool = bool(use_pool)

        self.branch_3x3 = nn.Conv2d(self.in_channels, c3, kernel_size=3, stride=1, padding=1, bias=False)
        self.branch_5x5 = nn.Conv2d(self.in_channels, c5, kernel_size=5, stride=1, padding=2, bias=False)
        self.branch_7x7 = nn.Conv2d(self.in_channels, c7, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if self.use_pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply parallel 3x3/5x5/7x7 branches, concatenate on channel dim, normalize, and pool."""
        b3 = self.branch_3x3(x)
        b5 = self.branch_5x5(x)
        b7 = self.branch_7x7(x)
        out = torch.cat((b3, b5, b7), dim=1)
        out = self.relu(self.bn(out))
        if self.pool is not None:
            out = self.pool(out)
        return out

    def extract_branch_activations(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return pre-BN raw feature maps for each kernel branch (detached on CPU)."""
        was_training = self.training
        try:
            self.eval()
            with torch.inference_mode():
                return {
                    "branch_3x3": self.branch_3x3(x).detach().cpu(),
                    "branch_5x5": self.branch_5x5(x).detach().cpu(),
                    "branch_7x7": self.branch_7x7(x).detach().cpu(),
                }
        finally:
            self.train(was_training)


class ResidualBlock(nn.Module):
    """Two-layer 3x3 residual block with optional 1x1 projection shortcut and 2x2 MaxPool."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(f"Channel counts must be positive, got {in_channels}->{out_channels}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.use_pool = bool(pool)

        self.conv1 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.out_channels)

        if self.in_channels != self.out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(self.out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu_out = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if self.use_pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute residual addition before post-addition ReLU and optional 2x2 MaxPool."""
        identity = self.shortcut(x)
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu_out(out + identity)
        if self.pool is not None:
            out = self.pool(out)
        return out


class MultiScaleTerrainCNN(nn.Module):
    """EXP05: Custom CNN replacing only Block 1 with a 32-channel MultiScaleStem.

    Preserves identical channel widths (32 -> 64 -> 128), Block 2/3 structure, GAP,
    Dropout(0.3), and Linear head as TerrainCNN to isolate the effect of multi-scale
    first-layer receptive fields (3x3, 5x5, 7x7) without residual connections.
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 4,
        stem_channels: Sequence[int] = (16, 8, 8),
        filters: Sequence[int] = (32, 64, 128),
        dropout: float = 0.3,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        if input_channels <= 0:
            raise ValueError(f"input_channels must be positive, got {input_channels}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if len(filters) < 2 or any(int(f) <= 0 for f in filters):
            raise ValueError(f"filters must have >= 2 positive stages, got {filters}")
        if sum(int(c) for c in stem_channels) != int(filters[0]):
            raise ValueError(
                f"sum(stem_channels)={sum(int(c) for c in stem_channels)} must equal filters[0]={filters[0]}"
            )
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")

        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.stem_channels = tuple(int(c) for c in stem_channels)
        self.filters = tuple(int(f) for f in filters)
        self.dropout_rate = float(dropout)
        self.image_size = int(image_size)

        self.stem = MultiScaleStem(
            in_channels=self.input_channels,
            branch_channels=self.stem_channels,
            use_pool=True,
        )
        blocks: list[nn.Sequential] = []
        in_ch = self.stem.out_channels
        for out_ch in self.filters[1:]:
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
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc = nn.Linear(self.filters[-1], self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized logits of shape (B, num_classes)."""
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = self.gap(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.fc(x)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture specification for checkpoint reconstruction."""
        return {
            "name": "multiscale_cnn",
            "input_channels": self.input_channels,
            "image_size": self.image_size,
            "num_classes": self.num_classes,
            "stem_channels": list(self.stem_channels),
            "filters": list(self.filters),
            "dropout": self.dropout_rate,
        }

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and non-trainable parameter counts directly from PyTorch."""
        return _count_model_parameters(self)

    def get_last_conv_module(self) -> nn.Module:
        """Return the final Conv2d layer for Grad-CAM and spatial attribution."""
        return self.blocks[-1][0]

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
                x = self.stem(x)
                rows.append({
                    "stage": f"Block 1 (MultiScaleStem {self.stem_channels} -> {self.stem.out_channels}ch-BN-ReLU-MaxPool)",
                    "output_shape": tuple(x.shape),
                    "parameters": int(sum(p.numel() for p in self.stem.parameters())),
                })
                for idx, block in enumerate(self.blocks, start=2):
                    x = block(x)
                    rows.append({
                        "stage": f"Block {idx} (Conv-BN-ReLU-MaxPool)",
                        "output_shape": tuple(x.shape),
                        "parameters": int(sum(p.numel() for p in block.parameters())),
                    })
                x = self.gap(x)
                rows.append({"stage": "GlobalAvgPool (AdaptiveAvgPool2d(1))", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.flatten(x)
                rows.append({"stage": "Flatten", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.dropout(x)
                rows.append({"stage": f"Dropout({self.dropout_rate})", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.fc(x)
                rows.append({
                    "stage": f"FullyConnected (Linear -> {self.num_classes} logits)",
                    "output_shape": tuple(x.shape),
                    "parameters": int(sum(p.numel() for p in self.fc.parameters())),
                })
        finally:
            self.train(was_training)
        return rows

    def extract_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Capture stage outputs and stem branch activations via forward hooks (CPU detached)."""
        targets: list[tuple[str, nn.Module]] = [
            ("stem_3x3", self.stem.branch_3x3),
            ("stem_5x5", self.stem.branch_5x5),
            ("stem_7x7", self.stem.branch_7x7),
            ("block_1", self.stem),
        ]
        targets.extend((f"block_{idx}", block) for idx, block in enumerate(self.blocks, start=2))
        return _capture_module_activations(self, targets, x)


class MSRTerrainCNN(nn.Module):
    """EXP06: Multi-Scale Residual TerrainCNN (MSR-TerrainCNN).

    Combines a 48-channel MultiScaleStem (16x 3x3 + 16x 5x5 + 16x 7x7) with two
    ResidualBlock stages (48->64 and 64->128) and a Global Average Pooling head.
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 4,
        stem_channels: Sequence[int] = (16, 16, 16),
        stage_channels: Sequence[int] = (64, 128),
        dropout: float = 0.3,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        if input_channels <= 0:
            raise ValueError(f"input_channels must be positive, got {input_channels}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not stage_channels or any(int(c) <= 0 for c in stage_channels):
            raise ValueError(f"stage_channels must be non-empty positive ints, got {stage_channels}")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}")

        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.stem_channels = tuple(int(c) for c in stem_channels)
        self.stage_channels = tuple(int(c) for c in stage_channels)
        self.dropout_rate = float(dropout)
        self.image_size = int(image_size)

        self.stem = MultiScaleStem(
            in_channels=self.input_channels,
            branch_channels=self.stem_channels,
            use_pool=True,
        )
        stages: list[ResidualBlock] = []
        in_ch = self.stem.out_channels
        for out_ch in self.stage_channels:
            stages.append(ResidualBlock(in_channels=in_ch, out_channels=out_ch, pool=True))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc = nn.Linear(self.stage_channels[-1], self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized logits of shape (B, num_classes)."""
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.gap(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.fc(x)

    def get_architecture_config(self) -> dict[str, Any]:
        """Return JSON-serializable architecture specification for checkpoint reconstruction."""
        return {
            "name": "msr_terrain_cnn",
            "input_channels": self.input_channels,
            "image_size": self.image_size,
            "num_classes": self.num_classes,
            "stem_channels": list(self.stem_channels),
            "stage_channels": list(self.stage_channels),
            "dropout": self.dropout_rate,
        }

    def count_parameters(self) -> dict[str, int]:
        """Return total, trainable, and non-trainable parameter counts directly from PyTorch."""
        return _count_model_parameters(self)

    def get_last_conv_module(self) -> nn.Module:
        """Return the final ResidualBlock main Conv2d layer for Grad-CAM."""
        return self.stages[-1].conv2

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
                x = self.stem(x)
                rows.append({
                    "stage": f"Stage 1 (MultiScaleStem {self.stem_channels} -> {self.stem.out_channels}ch-BN-ReLU-MaxPool)",
                    "output_shape": tuple(x.shape),
                    "parameters": int(sum(p.numel() for p in self.stem.parameters())),
                })
                for idx, stage in enumerate(self.stages, start=2):
                    x = stage(x)
                    rows.append({
                        "stage": f"Stage {idx} (ResidualBlock {stage.in_channels}->{stage.out_channels} + MaxPool)",
                        "output_shape": tuple(x.shape),
                        "parameters": int(sum(p.numel() for p in stage.parameters())),
                    })
                x = self.gap(x)
                rows.append({"stage": "GlobalAvgPool (AdaptiveAvgPool2d(1))", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.flatten(x)
                rows.append({"stage": "Flatten", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.dropout(x)
                rows.append({"stage": f"Dropout({self.dropout_rate})", "output_shape": tuple(x.shape), "parameters": 0})
                x = self.fc(x)
                rows.append({
                    "stage": f"FullyConnected (Linear -> {self.num_classes} logits)",
                    "output_shape": tuple(x.shape),
                    "parameters": int(sum(p.numel() for p in self.fc.parameters())),
                })
        finally:
            self.train(was_training)
        return rows

    def extract_feature_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Capture stage outputs and stem branch activations via forward hooks (CPU detached)."""
        targets: list[tuple[str, nn.Module]] = [
            ("stem_3x3", self.stem.branch_3x3),
            ("stem_5x5", self.stem.branch_5x5),
            ("stem_7x7", self.stem.branch_7x7),
            ("stage_1", self.stem),
        ]
        targets.extend((f"stage_{idx}", stage) for idx, stage in enumerate(self.stages, start=2))
        return _capture_module_activations(self, targets, x)


def build_cnn(architecture_config: dict[str, Any]) -> nn.Module:
    """Reconstruct a Custom CNN instance from saved checkpoint architecture metadata."""
    name = str(architecture_config.get("name", "custom_cnn"))
    input_channels = int(architecture_config.get("input_channels", 3))
    num_classes = int(architecture_config.get("num_classes", 4))
    dropout = float(architecture_config.get("dropout", 0.3))
    image_size = int(architecture_config.get("image_size", 64))

    if name == "custom_cnn":
        return TerrainCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            filters=tuple(int(f) for f in architecture_config.get("filters", (32, 64, 128))),
            dropout=dropout,
            image_size=image_size,
        )
    if name == "multiscale_cnn":
        return MultiScaleTerrainCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            stem_channels=tuple(int(c) for c in architecture_config.get("stem_channels", (16, 8, 8))),
            filters=tuple(int(f) for f in architecture_config.get("filters", (32, 64, 128))),
            dropout=dropout,
            image_size=image_size,
        )
    if name == "msr_terrain_cnn":
        return MSRTerrainCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            stem_channels=tuple(int(c) for c in architecture_config.get("stem_channels", (16, 16, 16))),
            stage_channels=tuple(int(c) for c in architecture_config.get("stage_channels", (64, 128))),
            dropout=dropout,
            image_size=image_size,
        )
    raise ValueError(
        f"Unsupported CNN architecture name {name!r}; expected 'custom_cnn', 'multiscale_cnn', or 'msr_terrain_cnn'."
    )


class CNNPatchPredictor(BasePatchPredictor):
    """Standardized 64x64 RGB patch predictor for trained Custom CNN checkpoints."""

    def __init__(
        self,
        model: nn.Module,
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
