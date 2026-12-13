"""Lightweight visualization and Grad-CAM explainability helpers for Custom CNNs.

Supports TerrainCNN (EXP01-EXP04), MultiScaleTerrainCNN (EXP05), and MSRTerrainCNN
(EXP06) using saved checkpoints and validation samples without retraining.

Import-safe: zero data loading or GPU initialization on import.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from src.models.cnn_utils import denormalize_tensor


def _resolve_last_conv(model: nn.Module) -> nn.Module:
    if hasattr(model, "get_last_conv_module"):
        return model.get_last_conv_module()
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("Model has no Conv2d layers for Grad-CAM.")
    return convs[-1]


def _normalize_filter_grid(weights: torch.Tensor) -> np.ndarray:
    arr = weights.detach().cpu().numpy()
    arr_min = arr.min()
    arr_max = arr.max()
    if arr_max - arr_min < 1e-8:
        return np.zeros_like(arr)
    return (arr - arr_min) / (arr_max - arr_min)


def visualize_first_layer_filters(
    model: nn.Module,
    save_path: str | Path | None = None,
    max_filters_per_group: int = 16,
) -> plt.Figure:
    """Plot learned RGB filters in the first convolutional layer or MultiScaleStem."""
    groups: list[tuple[str, torch.Tensor]] = []
    if hasattr(model, "stem"):
        stem = model.stem
        groups.append(("3x3 branch", stem.branch_3x3.weight))
        groups.append(("5x5 branch", stem.branch_5x5.weight))
        groups.append(("7x7 branch", stem.branch_7x7.weight))
    elif hasattr(model, "blocks"):
        groups.append(("Block 1 (3x3)", model.blocks[0][0].weight))
    else:
        first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
        groups.append(("First Conv2d", first_conv.weight))

    n_rows = len(groups)
    n_cols = max(min(w.shape[0], max_filters_per_group) for _, w in groups)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(max(8, n_cols * 0.9), max(2.4, n_rows * 1.4)))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (g_name, w) in enumerate(groups):
        norm_w = _normalize_filter_grid(w)
        count = min(w.shape[0], n_cols)
        for c in range(n_cols):
            ax = axes[r, c]
            if c < count:
                filt = np.transpose(norm_w[c], (1, 2, 0))
                if filt.shape[2] != 3:
                    ax.imshow(filt.mean(axis=2), cmap="viridis")
                else:
                    ax.imshow(filt)
                if c == 0:
                    ax.set_ylabel(g_name, fontsize=8, rotation=0, labelpad=35, va="center")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("First-Layer Convolutional Filters", fontsize=11)
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def visualize_stage_feature_maps(
    model: nn.Module,
    image_tensor: torch.Tensor,
    save_path: str | Path | None = None,
    channel_index: int = 0,
) -> plt.Figure:
    """Plot stage-level feature maps captured from model.extract_feature_maps()."""
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    device = next(model.parameters()).device
    fmaps = model.extract_feature_maps(image_tensor.to(device))
    stage_items = [
        (k, v) for k, v in fmaps.items()
        if not k.startswith("stem_")
    ]
    if not stage_items:
        stage_items = list(fmaps.items())

    fig, axes = plt.subplots(1, len(stage_items), figsize=(3.2 * len(stage_items), 3.2))
    if len(stage_items) == 1:
        axes = [axes]
    for ax, (name, act) in zip(axes, stage_items):
        ch = min(channel_index, act.shape[1] - 1)
        ax.imshow(act[0, ch].numpy(), cmap="viridis")
        ax.set_title(f"{name} ch{ch}\n{tuple(act.shape[1:])}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Stage-Level Feature Maps", fontsize=11)
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def compare_multiscale_branch_activations(
    model: nn.Module,
    image_tensor: torch.Tensor,
    save_path: str | Path | None = None,
) -> tuple[plt.Figure, dict[str, dict[str, float]]]:
    """Compare spatial activations and mean energy across 3x3, 5x5, and 7x7 stem branches."""
    if not hasattr(model, "stem"):
        raise ValueError("Model does not have a MultiScaleStem attribute (`stem`).")
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    device = next(model.parameters()).device
    branch_maps = model.stem.extract_branch_activations(image_tensor.to(device))

    stats: dict[str, dict[str, float]] = {}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    keys = ("branch_3x3", "branch_5x5", "branch_7x7")
    for ax, key in zip(axes[:3], keys):
        act = branch_maps[key][0].abs()
        mean_map = act.mean(dim=0).numpy()
        stats[key] = {
            "mean_abs_activation": float(act.mean().item()),
            "max_abs_activation": float(act.max().item()),
            "channels": int(act.shape[0]),
        }
        ax.imshow(mean_map, cmap="magma")
        ax.set_title(f"{key} ({act.shape[0]}ch)\nmean={stats[key]['mean_abs_activation']:.3f}", fontsize=9)
        ax.axis("off")

    axes[3].bar(
        [k.replace("branch_", "") for k in keys],
        [stats[k]["mean_abs_activation"] for k in keys],
        color=["#264653", "#2a9d8f", "#e76f51"],
    )
    axes[3].set_title("Mean |Activation| by Kernel", fontsize=9)
    axes[3].set_ylabel("Mean |Activation|")
    axes[3].grid(axis="y", alpha=0.3)

    fig.suptitle("MultiScaleStem Branch Activation Comparison", fontsize=11)
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig, stats


def compute_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute Grad-CAM heatmap in [0, 1] at the final convolutional layer."""
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    device = next(model.parameters()).device
    inp = image_tensor.to(device)
    target_conv = _resolve_last_conv(model)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    h_fwd = target_conv.register_forward_hook(_fwd_hook)
    h_bwd = target_conv.register_full_backward_hook(_bwd_hook)
    was_training = model.training
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(inp)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        cls_idx = pred_idx if target_class is None else int(target_class)
        score = logits[0, cls_idx]
        score.backward()

        act = activations[0][0].detach()
        grad = gradients[0][0].detach()
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        cam_np = cam.cpu().numpy()
        cam_max = float(cam_np.max())
        if cam_max > 1e-8:
            cam_np = cam_np / cam_max
        else:
            cam_np = np.zeros_like(cam_np)
        conf = float(probs[0, pred_idx].detach().cpu().item())
        return cam_np, pred_idx, conf
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def visualize_gradcam_samples(
    model: nn.Module,
    samples_rgb: Sequence[np.ndarray],
    metadata_list: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    normalization: dict[str, Sequence[float]],
    device: torch.device | str = "cpu",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Visualize RGB patches alongside Grad-CAM overlays for selected samples."""
    if not samples_rgb:
        raise ValueError("samples_rgb cannot be empty.")
    target_device = torch.device(device)
    model = model.to(target_device)
    mean = [float(v) for v in normalization["mean"]]
    std = [float(v) for v in normalization["std"]]
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    n = len(samples_rgb)
    fig, axes = plt.subplots(2, n, figsize=(max(4, 2.8 * n), 5.6))
    if n == 1:
        axes = np.expand_dims(axes, axis=1)

    for col, (rgb, meta) in enumerate(zip(samples_rgb, metadata_list)):
        tensor = eval_tf(Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")).unsqueeze(0)
        cam, pred_idx, conf = compute_gradcam(model, tensor)
        cam_resized = np.asarray(
            Image.fromarray((cam * 255).astype(np.uint8)).resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        vis_img = denormalize_tensor(tensor[0], mean, std)

        axes[0, col].imshow(vis_img)
        axes[0, col].set_title(
            f"T:{meta.get('true_label', '?')} | P:{class_names[pred_idx]}\nconf={conf:.2f} ({meta.get('sequence', '')})",
            fontsize=8,
        )
        axes[0, col].axis("off")

        axes[1, col].imshow(vis_img)
        axes[1, col].imshow(cam_resized, cmap="jet", alpha=0.45)
        axes[1, col].set_title("Grad-CAM (Last Conv)", fontsize=8)
        axes[1, col].axis("off")

    fig.suptitle("Grad-CAM Spatial Attribution on Validation Patches", fontsize=11)
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
