"""Inference latency and complexity benchmarking for Custom CNN architectures.

Measures both model-forward-only timing (pre-built normalized tensors on device)
and end-to-end preprocessing + inference timing (RGB uint8 patches -> ToTensor ->
Normalize -> device transfer -> forward -> softmax), with warmup and CUDA sync.

Import-safe: zero GPU initialization or data loading on import.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from src.models.cnn import build_cnn
from src.models.cnn_utils import profile_cnn_complexity


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_cnn_latency(
    model: nn.Module,
    normalization: dict[str, Sequence[float]],
    device: torch.device | str = "cpu",
    batch_sizes: Sequence[int] = (1, 64),
    warmup: int = 20,
    repeats: int = 100,
    image_size: int = 64,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure model-forward-only and end-to-end RGB patch inference latency.

    Returns one summary dictionary per batch size in ``batch_sizes``.
    """
    target_device = torch.device(device)
    mean = [float(v) for v in normalization["mean"]]
    std = [float(v) for v in normalization["std"]]
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    rng = np.random.default_rng(seed)
    was_training = model.training
    model = model.to(target_device)
    rows: list[dict[str, Any]] = []
    try:
        model.eval()
        for bs in batch_sizes:
            bs_int = int(bs)
            if bs_int <= 0:
                raise ValueError(f"batch_size must be positive, got {bs_int}")
            raw_patches = [
                rng.integers(0, 256, (image_size, image_size, 3), dtype=np.uint8)
                for _ in range(bs_int)
            ]
            pre_tensors = torch.stack(
                [eval_tf(Image.fromarray(p, mode="RGB")) for p in raw_patches], dim=0
            ).to(target_device)

            with torch.inference_mode():
                for _ in range(warmup):
                    _ = model(pre_tensors)
                _sync_if_cuda(target_device)

                fwd_times_ms: list[float] = []
                for _ in range(repeats):
                    _sync_if_cuda(target_device)
                    t0 = time.perf_counter()
                    _ = model(pre_tensors)
                    _sync_if_cuda(target_device)
                    fwd_times_ms.append((time.perf_counter() - t0) * 1000.0)

                for _ in range(max(5, warmup // 4)):
                    batch_t = torch.stack(
                        [eval_tf(Image.fromarray(p, mode="RGB")) for p in raw_patches], dim=0
                    ).to(target_device)
                    _ = torch.softmax(model(batch_t), dim=1).cpu()
                _sync_if_cuda(target_device)

                e2e_times_ms: list[float] = []
                for _ in range(repeats):
                    _sync_if_cuda(target_device)
                    t0 = time.perf_counter()
                    batch_t = torch.stack(
                        [eval_tf(Image.fromarray(p, mode="RGB")) for p in raw_patches], dim=0
                    ).to(target_device)
                    _ = torch.softmax(model(batch_t), dim=1).cpu()
                    _sync_if_cuda(target_device)
                    e2e_times_ms.append((time.perf_counter() - t0) * 1000.0)

            fwd_arr = np.asarray(fwd_times_ms, dtype=np.float64)
            e2e_arr = np.asarray(e2e_times_ms, dtype=np.float64)
            rows.append({
                "device": str(target_device),
                "batch_size": bs_int,
                "warmup": int(warmup),
                "repeats": int(repeats),
                "forward_only_ms_per_batch_mean": float(fwd_arr.mean()),
                "forward_only_ms_per_batch_std": float(fwd_arr.std()),
                "forward_only_ms_per_patch_mean": float(fwd_arr.mean() / bs_int),
                "forward_only_patches_per_sec": float((bs_int * 1000.0) / fwd_arr.mean()),
                "end_to_end_ms_per_batch_mean": float(e2e_arr.mean()),
                "end_to_end_ms_per_batch_std": float(e2e_arr.std()),
                "end_to_end_ms_per_patch_mean": float(e2e_arr.mean() / bs_int),
                "end_to_end_patches_per_sec": float((bs_int * 1000.0) / e2e_arr.mean()),
            })
    finally:
        model.train(was_training)
    return rows


def summarize_model_architectures(
    architecture_specs: Sequence[tuple[str, dict[str, Any]]],
    normalization: dict[str, Sequence[float]] | None = None,
    devices: Sequence[torch.device | str] = ("cpu",),
    batch_sizes: Sequence[int] = (1, 64),
    warmup: int = 10,
    repeats: int = 30,
) -> list[dict[str, Any]]:
    """Profile parameters, MACs/FLOPs, and optional latency across CNN architectures."""
    norm = normalization or {"mean": [0.3794, 0.3619, 0.3504], "std": [0.2017, 0.2002, 0.1963]}
    summaries: list[dict[str, Any]] = []
    for label, arch_cfg in architecture_specs:
        model = build_cnn(arch_cfg)
        complexity = profile_cnn_complexity(model)
        latencies: list[dict[str, Any]] = []
        for dev in devices:
            latencies.extend(
                benchmark_cnn_latency(
                    model=model,
                    normalization=norm,
                    device=dev,
                    batch_sizes=batch_sizes,
                    warmup=warmup,
                    repeats=repeats,
                    image_size=int(arch_cfg.get("image_size", 64)),
                )
            )
        summaries.append({
            "label": label,
            "architecture_config": dict(arch_cfg),
            "complexity": complexity,
            "latencies": latencies,
        })
    return summaries
