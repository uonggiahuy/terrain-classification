"""Reusable dataset, normalization, augmentation, checkpoint, and evaluation helpers for CNN.

Import-safe: no dataset reading, GPU allocation, or training side effects on import.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import random
import subprocess
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

SPLITS = ("train", "val", "test")
REQUIRED_MANIFEST_COLUMNS = ("patch_path", "split", "sequence", "frame", "label")


def seed_everything(seed: int, deterministic_cudnn: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA RNGs reproducibly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _to_cpu_uint8(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize a PyTorch RNG state tensor onto CPU uint8 (ByteTensor)."""
    return tensor.detach().to(device="cpu", dtype=torch.uint8)


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, and CPU-normalized PyTorch CPU/CUDA RNG states."""
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = [_to_cpu_uint8(s) for s in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": _to_cpu_uint8(torch.get_rng_state()),
        "torch_cuda": cuda_states,
    }


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore previously captured RNG states safely across CPU/CUDA map_location."""
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("numpy") is not None:
        np.random.set_state(states["numpy"])
    if states.get("torch_cpu") is not None:
        torch.set_rng_state(_to_cpu_uint8(states["torch_cpu"]))
    if states.get("torch_cuda") is not None and torch.cuda.is_available():
        cuda_states = [_to_cpu_uint8(s) for s in states["torch_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def make_dataloader_generator(seed: int) -> torch.Generator:
    """Create a seeded CPU torch.Generator for reproducible DataLoader shuffling."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNG inside each DataLoader worker from PyTorch's worker seed."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class LossAccumulator:
    """Exact epoch-level loss accumulator for unweighted or weighted CrossEntropyLoss(reduction='mean').

    For weighted CrossEntropyLoss(weight=w, reduction='mean'), PyTorch divides the sum of
    per-sample weighted losses by sum(w[targets]) rather than batch_size. Using batch_size
    as the weight skews epoch averages whenever batch sizes or class counts vary.
    """

    def __init__(self) -> None:
        self.numerator: float = 0.0
        self.denominator: float = 0.0

    def update(
        self,
        batch_loss_mean: float,
        targets: torch.Tensor,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        """Accumulate one batch mean loss weighted by its true CrossEntropy denominator."""
        if targets.numel() == 0:
            return
        if class_weights is None:
            denom = float(targets.numel())
        else:
            w = class_weights.detach().to(device=targets.device, dtype=torch.float64)
            denom = float(w[targets].sum().item())
        self.numerator += float(batch_loss_mean) * denom
        self.denominator += denom

    def compute(self) -> float:
        """Return exact epoch mean loss across all accumulated samples."""
        if self.denominator <= 0.0:
            return 0.0
        return self.numerator / self.denominator


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_git_sha(project_root: Path) -> str | None:
    """Return current Git commit SHA or None if git is unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_library_versions() -> dict[str, str]:
    """Collect installed versions of key training and evaluation libraries."""
    packages = ("numpy", "pandas", "Pillow", "scikit-learn", "torch", "torchvision", "PyYAML")
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def load_and_validate_cnn_manifest(
    manifest_path: str | Path,
    dataset_root: str | Path,
    class_mapping: dict[str, int],
    verify_files: bool = False,
) -> pd.DataFrame:
    """Load a CNN manifest CSV and enforce logical split v2 and zero leakage contracts.

    Always treats the manifest `split` column as the single source of truth;
    never infers split from directory names inside `patch_path`.
    """
    m_path = Path(manifest_path)
    root = Path(dataset_root).resolve()
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {m_path}")

    df = pd.read_csv(m_path, keep_default_na=False)
    missing_cols = set(REQUIRED_MANIFEST_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {sorted(missing_cols)}")
    if df.empty:
        raise ValueError(f"Manifest is empty: {m_path}")

    req = list(REQUIRED_MANIFEST_COLUMNS)
    if df[req].isna().any().any() or (df[req] == "").any().any():
        raise ValueError("Manifest contains missing or empty required values.")
    if df["patch_path"].duplicated().any():
        raise ValueError("Manifest contains duplicate patch_path entries.")
    if not set(df["split"]).issubset(SPLITS):
        raise ValueError(f"Invalid split values: {sorted(set(df['split']) - set(SPLITS))}")
    if not set(df["label"]).issubset(class_mapping):
        raise ValueError(f"Unknown class labels: {sorted(set(df['label']) - set(class_mapping))}")
    if (df.groupby("sequence")["split"].nunique() > 1).any():
        raise ValueError("Sequence leakage detected across splits in manifest.")
    if (df.groupby(["sequence", "frame"])["split"].nunique() > 1).any():
        raise ValueError("Frame leakage detected across splits in manifest.")
    if "size" in df.columns and not (pd.to_numeric(df["size"]) == 64).all():
        raise ValueError("Expected patch size 64 for all rows in manifest.")

    for rel_str in df["patch_path"]:
        rel = Path(rel_str)
        if rel.is_absolute():
            raise ValueError(f"Absolute patch_path is forbidden: {rel_str}")
        resolved = (root / rel).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Unsafe patch_path escaping dataset_root: {rel_str}")
        if verify_files and not resolved.is_file():
            raise FileNotFoundError(f"Missing patch image on disk: {resolved}")

    return df


class RUGDPatchDataset(Dataset):
    """Custom PyTorch Dataset reading 64x64 RGB patches from a validated manifest CSV.

    Split selection is driven strictly by `manifest_df['split'] == split`, ignoring
    folder names inside `patch_path`.
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        dataset_root: str | Path,
        split: str,
        class_mapping: dict[str, int],
        transform: Any = None,
        image_size: int = 64,
        return_metadata: bool = False,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if not class_mapping or sorted(class_mapping.values()) != list(range(len(class_mapping))):
            raise ValueError("class_mapping must assign contiguous integer IDs 0..K-1.")

        self.dataset_root = Path(dataset_root)
        self.split = split
        self.class_mapping = dict(class_mapping)
        self.transform = transform
        self.image_size = int(image_size)
        self.return_metadata = bool(return_metadata)

        sub = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No rows found for split={split!r} in manifest.")
        unknown = set(sub["label"]) - set(self.class_mapping)
        if unknown:
            raise ValueError(f"Manifest split={split!r} contains unmapped labels: {sorted(unknown)}")

        self.df = sub
        self.patch_paths = sub["patch_path"].tolist()
        self.labels_str = sub["label"].tolist()
        self.targets = [self.class_mapping[lbl] for lbl in self.labels_str]
        self.sequences = sub["sequence"].tolist()
        self.frames = sub["frame"].tolist()

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        rel_path = self.patch_paths[index]
        full_path = self.dataset_root / rel_path
        try:
            with Image.open(full_path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                else:
                    img.load()
                if img.size != (self.image_size, self.image_size):
                    raise ValueError(
                        f"Expected image size {(self.image_size, self.image_size)}, got {img.size} at {full_path}"
                    )
                rgb_img = img.copy()
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid patch image at {full_path}: {exc}") from exc

        tensor = self.transform(rgb_img) if self.transform is not None else transforms.ToTensor()(rgb_img)
        target = int(self.targets[index])
        if not self.return_metadata:
            return tensor, target
        meta = {
            "patch_path": rel_path,
            "sequence": self.sequences[index],
            "frame": self.frames[index],
            "split": self.split,
            "label": self.labels_str[index],
        }
        return tensor, target, meta


def compute_streaming_rgb_stats(
    manifest_df: pd.DataFrame,
    dataset_root: str | Path,
    class_mapping: dict[str, int],
    image_size: int = 64,
    batch_size: int = 256,
    num_workers: int = 0,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[float], list[float], int]:
    """Compute exact pixel-wise RGB mean and std in [0, 1] strictly from `split == 'train'`."""
    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    if train_df.empty:
        raise ValueError("Cannot compute normalization stats: manifest has no 'train' rows.")
    if max_samples is not None and max_samples < len(train_df):
        train_df = train_df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    dataset = RUGDPatchDataset(
        manifest_df=train_df,
        dataset_root=dataset_root,
        split="train",
        class_mapping=class_mapping,
        transform=transforms.ToTensor(),
        image_size=image_size,
        return_metadata=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sq_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0
    for images, _ in loader:
        batch_pixels = images.shape[0] * images.shape[2] * images.shape[3]
        total_pixels += batch_pixels
        imgs64 = images.to(dtype=torch.float64)
        channel_sum += imgs64.sum(dim=(0, 2, 3))
        channel_sq_sum += (imgs64 * imgs64).sum(dim=(0, 2, 3))

    mean = channel_sum / total_pixels
    var = (channel_sq_sum / total_pixels) - (mean * mean)
    std = torch.sqrt(torch.clamp(var, min=1e-12))
    return [float(v) for v in mean.tolist()], [float(v) for v in std.tolist()], len(dataset)


def get_or_compute_train_full_normalization(
    manifest_full_path: str | Path,
    dataset_root: str | Path,
    cache_path: str | Path,
    class_mapping: dict[str, int],
    split_version: str = "rugd_seq_split_v2",
    image_size: int = 64,
    batch_size: int = 256,
    num_workers: int = 4,
    compute_full_if_missing: bool = True,
    preview_samples: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Load fingerprinted Train Full RGB normalization stats or compute them via streaming.

    When `compute_full_if_missing=False` and no valid cache exists yet, computes quick
    preview stats on `preview_samples` Train Full images without writing the official cache.
    """
    m_path = Path(manifest_full_path)
    c_path = Path(cache_path)
    manifest_sha = compute_file_sha256(m_path)

    if c_path.is_file():
        cached = json.loads(c_path.read_text(encoding="utf-8"))
        matches = (
            cached.get("manifest_sha256") == manifest_sha
            and cached.get("split_version") == split_version
            and cached.get("split_used") == "train"
            and cached.get("image_size") == image_size
            and cached.get("color_space") == "RGB"
            and cached.get("pixel_scale") == "0_to_1"
            and isinstance(cached.get("mean"), list)
            and isinstance(cached.get("std"), list)
            and len(cached["mean"]) == 3
            and len(cached["std"]) == 3
        )
        if matches:
            cached["loaded_from_cache"] = True
            cached["is_official_full_stats"] = True
            return cached

    manifest_df = load_and_validate_cnn_manifest(m_path, dataset_root, class_mapping)
    max_samples = None if compute_full_if_missing else preview_samples
    mean, std, num_images = compute_streaming_rgb_stats(
        manifest_df=manifest_df,
        dataset_root=dataset_root,
        class_mapping=class_mapping,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers if compute_full_if_missing else 0,
        max_samples=max_samples,
        seed=seed,
    )
    payload: dict[str, Any] = {
        "mean": mean,
        "std": std,
        "num_train_images": int(num_images),
        "manifest_path": str(m_path),
        "manifest_sha256": manifest_sha,
        "split_version": split_version,
        "split_used": "train",
        "image_size": int(image_size),
        "color_space": "RGB",
        "pixel_scale": "0_to_1",
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "loaded_from_cache": False,
        "is_official_full_stats": bool(compute_full_if_missing),
    }
    if compute_full_if_missing:
        c_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = c_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, c_path)
    return payload


def build_cnn_transforms(
    mean: Sequence[float],
    std: Sequence[float],
    use_augmentation: bool = False,
    aug_config: dict[str, Any] | None = None,
    image_size: int = 64,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train (optional terrain-safe augmentation) and deterministic eval transforms."""
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])
    if not use_augmentation:
        return eval_transform, eval_transform

    cfg = aug_config or {}
    flip_p = float(cfg.get("horizontal_flip_p", 0.5))
    rot_deg = float(cfg.get("rotation_degrees", 10))
    pad_px = int(cfg.get("reflect_pad", 6))
    cj = cfg.get("color_jitter", {})
    blur_p = float(cfg.get("gaussian_blur_p", 0.15))
    blur_k = int(cfg.get("gaussian_blur_kernel_size", 3))
    blur_sigma = tuple(float(v) for v in cfg.get("gaussian_blur_sigma", (0.1, 1.0)))

    ops: list[Any] = [transforms.RandomHorizontalFlip(p=flip_p)]
    if rot_deg > 0:
        if pad_px > 0:
            ops.append(transforms.Pad(padding=pad_px, padding_mode="reflect"))
        ops.append(transforms.RandomRotation(degrees=rot_deg, interpolation=InterpolationMode.BILINEAR))
        if pad_px > 0:
            ops.append(transforms.CenterCrop(image_size))
    if cj:
        ops.append(
            transforms.ColorJitter(
                brightness=float(cj.get("brightness", 0.15)),
                contrast=float(cj.get("contrast", 0.15)),
                saturation=float(cj.get("saturation", 0.15)),
                hue=float(cj.get("hue", 0.02)),
            )
        )
    if blur_p > 0:
        ops.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=blur_k, sigma=blur_sigma)],
                p=blur_p,
            )
        )
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])
    return transforms.Compose(ops), eval_transform


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Convert a normalized (3, H, W) tensor back into an (H, W, 3) float image in [0, 1]."""
    img = tensor.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * float(std[c]) + float(mean[c])
    return np.clip(img.permute(1, 2, 0).numpy(), 0.0, 1.0)


def compute_class_weights_from_train(
    train_df: pd.DataFrame,
    class_mapping: dict[str, int],
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Compute inverse-sqrt normalized class weights strictly from the Train split."""
    if train_df.empty:
        raise ValueError("train_df cannot be empty when computing class weights.")
    if not (train_df["split"] == "train").all():
        raise ValueError("Class weights must be computed strictly from 'train' split rows.")

    ordered_classes = sorted(class_mapping, key=class_mapping.__getitem__)
    counts_series = train_df["label"].value_counts()
    counts = np.array([int(counts_series.get(name, 0)) for name in ordered_classes], dtype=np.float64)
    if np.any(counts <= 0):
        raise ValueError(f"Every class must have >= 1 train sample, got counts={counts.tolist()}")

    raw_weights = 1.0 / np.sqrt(counts)
    norm_weights = raw_weights / raw_weights.mean()
    total = float(counts.sum())
    summary = pd.DataFrame({
        "class_index": [class_mapping[name] for name in ordered_classes],
        "class_name": ordered_classes,
        "train_samples": counts.astype(int),
        "class_ratio_pct": np.round(100.0 * counts / total, 2),
        "class_weight": np.round(norm_weights, 6),
    })
    return torch.tensor(norm_weights, dtype=torch.float32), summary


def build_weighted_random_sampler(
    train_df: pd.DataFrame,
    class_mapping: dict[str, int],
) -> WeightedRandomSampler:
    """Optional WeightedRandomSampler (disabled in EXP01-EXP04 by default)."""
    weights_tensor, _ = compute_class_weights_from_train(train_df, class_mapping)
    sample_weights = torch.tensor(
        [float(weights_tensor[class_mapping[lbl]]) for lbl in train_df["label"]],
        dtype=torch.double,
    )
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)


def resolve_experiment_config(
    cnn_cfg: dict[str, Any],
    dataset_cfg: dict[str, Any],
    experiment_id: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge configs/cnn.yaml, configs/dataset.yaml, preset (EXP01-EXP04), and notebook overrides."""
    presets = cnn_cfg.get("experiment_presets", {})
    if experiment_id not in presets:
        raise ValueError(f"Unknown EXPERIMENT_ID {experiment_id!r}; expected one of {sorted(presets)}")
    preset = presets[experiment_id]
    ov = overrides or {}

    base_model = dict(cnn_cfg["model"])
    preset_model = dict(preset.get("model") or {})
    arch_name = str(preset_model.get("name", base_model.get("name", "custom_cnn")))
    model_cfg: dict[str, Any] = {
        "name": arch_name,
        "input_channels": int(preset_model.get("input_channels", base_model.get("input_channels", 3))),
        "image_size": int(preset_model.get("image_size", base_model.get("image_size", 64))),
        "num_classes": int(preset_model.get("num_classes", base_model.get("num_classes", 4))),
    }
    if "stem_channels" in preset_model:
        model_cfg["stem_channels"] = [int(v) for v in preset_model["stem_channels"]]
    if "stage_channels" in preset_model:
        model_cfg["stage_channels"] = [int(v) for v in preset_model["stage_channels"]]
    elif "filters" in preset_model:
        model_cfg["filters"] = [int(v) for v in preset_model["filters"]]
    elif arch_name != "msr_terrain_cnn" and "filters" in base_model:
        model_cfg["filters"] = [int(v) for v in base_model["filters"]]
    model_cfg["dropout"] = float(preset_model.get("dropout", base_model.get("dropout", 0.3)))

    if ov.get("filters") is not None:
        model_cfg["filters"] = [int(v) for v in ov["filters"]]
    if ov.get("dropout") is not None:
        model_cfg["dropout"] = float(ov["dropout"])

    class_mapping = dict(dataset_cfg["class_mapping"])
    if int(model_cfg["num_classes"]) != len(class_mapping):
        raise ValueError(
            f"Model num_classes ({model_cfg['num_classes']}) != len(class_mapping) ({len(class_mapping)})"
        )

    train_cfg = dict(cnn_cfg["training"])
    for key in ("epochs", "batch_size", "learning_rate", "early_stopping_patience", "seed", "use_amp", "num_workers", "use_scheduler", "weight_decay"):
        if ov.get(key) is not None:
            train_cfg[key] = ov[key]

    variant = str(ov.get("dataset_variant") or preset["dataset_variant"])
    if variant not in ("full", "reduced"):
        raise ValueError(f"Invalid dataset_variant: {variant!r}")

    use_aug = bool(preset["use_augmentation"] if ov.get("use_augmentation") is None else ov["use_augmentation"])
    use_weighted = bool(preset["use_weighted_loss"] if ov.get("use_weighted_loss") is None else ov["use_weighted_loss"])
    use_sampler = bool(preset.get("use_weighted_sampler", False) if ov.get("use_weighted_sampler") is None else ov["use_weighted_sampler"])

    cnn_variants = dataset_cfg.get("cnn_variants", {})
    full_manifest_rel = cnn_variants.get("full", {}).get("manifest")
    reduced_manifest_rel = cnn_variants.get("reduced", {}).get("manifest")
    active_manifest_rel = cnn_variants.get(variant, {}).get("manifest")

    return {
        "experiment_id": experiment_id,
        "preset_name": preset["name"],
        "description": preset.get("description", ""),
        "dataset_name": cnn_cfg.get("dataset_name", dataset_cfg.get("dataset_name", dataset_cfg.get("dataset"))),
        "dataset_variant": variant,
        "manifest_rel_path": active_manifest_rel,
        "manifest_full_rel_path": full_manifest_rel,
        "manifest_reduced_rel_path": reduced_manifest_rel,
        "dataset_root_rel_path": dataset_cfg["paths"]["dataset_root"],
        "split_version": dataset_cfg["split"]["canonical_identifier"],
        "dataset_version": dataset_cfg["dataset_version"],
        "class_mapping": class_mapping,
        "class_names": sorted(class_mapping, key=class_mapping.__getitem__),
        "use_augmentation": use_aug,
        "use_weighted_loss": use_weighted,
        "use_weighted_sampler": use_sampler,
        "augmentation": dict(cnn_cfg.get("augmentation", {})),
        "normalization_cache_rel_path": cnn_cfg.get(
            "normalization_cache_path",
            "data/processed/cnn_train_full_normalization_rugd_hard_surface_v2.json",
        ),
        "model": model_cfg,
        "training": train_cfg,
    }


class EarlyStopping:
    """Stop training when Validation Macro-F1 fails to improve for `patience` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-6) -> None:
        if patience <= 0:
            raise ValueError(f"patience must be positive, got {patience}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score: float = -float("inf")
        self.best_epoch: int = 0
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, score: float, epoch: int) -> bool:
        """Update state with current epoch metric; return True if new best."""
        if score > self.best_score + self.min_delta:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> dict[str, Any]:
        """Serialize early stopping state for checkpoint resume."""
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore early stopping state from checkpoint."""
        self.patience = int(state["patience"])
        self.min_delta = float(state["min_delta"])
        self.best_score = float(state["best_score"])
        self.best_epoch = int(state["best_epoch"])
        self.counter = int(state["counter"])
        self.should_stop = bool(state["should_stop"])


def save_json_atomic(path: str | Path, payload: Any) -> None:
    """Atomically write JSON with fsync and temp-file cleanup on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_cnn_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically save a PyTorch CNN checkpoint dictionary with fsync and cleanup."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_cnn_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a trusted local PyTorch CNN checkpoint and keep RNG/generator states on CPU uint8."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    rng = ckpt.get("rng_states")
    if isinstance(rng, dict):
        if rng.get("torch_cpu") is not None:
            rng["torch_cpu"] = _to_cpu_uint8(rng["torch_cpu"])
        if rng.get("torch_cuda") is not None:
            rng["torch_cuda"] = [_to_cpu_uint8(s) for s in rng["torch_cuda"]]
    if ckpt.get("dataloader_generator_state") is not None:
        ckpt["dataloader_generator_state"] = _to_cpu_uint8(ckpt["dataloader_generator_state"])
    return ckpt


def validate_execution_flags(
    run_training: bool,
    run_test_evaluation: bool,
    resume_training: bool,
    resume_run_id: str | None,
) -> None:
    """Prevent unsafe flag combinations in the notebook central configuration cell."""
    if run_training and run_test_evaluation:
        raise ValueError(
            "Không cho phép bật đồng thời RUN_TRAINING=True và RUN_TEST_EVALUATION=True. "
            "Hãy train và chọn mô hình tốt nhất trên Validation trước khi đánh giá Test."
        )
    if resume_training and not run_training:
        raise ValueError("RESUME_TRAINING=True yêu cầu RUN_TRAINING=True.")
    if resume_training and not resume_run_id:
        raise ValueError("RESUME_TRAINING=True yêu cầu chỉ định RESUME_RUN_ID.")


def validate_evaluation_checkpoint(
    checkpoint: dict[str, Any],
    expected_run_id: str,
    dataset_cfg: dict[str, Any],
    project_root: Path,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify checkpoint & metadata consistency against current dataset/split before evaluation."""
    required = (
        "model_state_dict", "architecture_config", "class_mapping",
        "normalization", "dataset_variant", "split_version", "manifest_sha256",
    )
    missing = [k for k in required if k not in checkpoint]
    if missing:
        raise ValueError(f"Evaluation checkpoint missing required fields: {missing}")

    if checkpoint.get("run_id") is not None and checkpoint.get("run_id") != expected_run_id:
        raise ValueError(
            f"Evaluation run_id mismatch: expected {expected_run_id!r}, checkpoint has {checkpoint.get('run_id')!r}"
        )
    if checkpoint["class_mapping"] != dataset_cfg["class_mapping"]:
        raise ValueError(
            f"Evaluation class_mapping mismatch: checkpoint={checkpoint['class_mapping']} != dataset.yaml={dataset_cfg['class_mapping']}"
        )
    canonical_split = dataset_cfg["split"]["canonical_identifier"]
    if checkpoint["split_version"] != canonical_split:
        raise ValueError(
            f"Evaluation split_version mismatch: checkpoint={checkpoint['split_version']!r} != {canonical_split!r}"
        )

    variant = checkpoint["dataset_variant"]
    if variant not in dataset_cfg.get("cnn_variants", {}):
        raise ValueError(f"Unknown checkpoint dataset_variant {variant!r}")
    manifest_rel = dataset_cfg["cnn_variants"][variant].get("manifest")
    if not manifest_rel:
        raise FileNotFoundError(
            f"Manifest for checkpoint variant {variant!r} is not configured (None) in configs/dataset.yaml."
        )
    manifest_path = project_root / manifest_rel
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest for checkpoint variant {variant!r} not found: {manifest_path}")
    actual_sha = compute_file_sha256(manifest_path)
    if checkpoint["manifest_sha256"] != actual_sha:
        raise ValueError(
            f"Evaluation manifest SHA-256 mismatch for variant {variant!r}: "
            f"checkpoint={checkpoint['manifest_sha256'][:12]} != disk={actual_sha[:12]}"
        )

    if metadata_path is not None:
        m_path = Path(metadata_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Expected checkpoint metadata.json missing: {m_path}")
        meta = json.loads(m_path.read_text(encoding="utf-8"))
        if meta.get("run_id") != expected_run_id:
            raise ValueError(f"metadata.json run_id mismatch: {meta.get('run_id')!r} != {expected_run_id!r}")
        if meta.get("class_to_index") != checkpoint["class_mapping"]:
            raise ValueError("metadata.json class_to_index disagrees with checkpoint.")
        if meta.get("split_identifier") != checkpoint["split_version"]:
            raise ValueError("metadata.json split_identifier disagrees with checkpoint.")
        if meta.get("manifest_sha256") != checkpoint["manifest_sha256"]:
            raise ValueError("metadata.json manifest_sha256 disagrees with checkpoint.")

    return {
        "dataset_variant": variant,
        "manifest_path": manifest_path,
        "architecture_config": checkpoint["architecture_config"],
        "normalization": checkpoint["normalization"],
    }


def validate_resume_compatibility(
    checkpoint: dict[str, Any],
    effective_config: dict[str, Any],
    normalization: dict[str, Any],
    manifest_sha256: str,
    expected_run_id: str | None = None,
    allow_extend_epochs: bool = False,
) -> None:
    """Reject incompatible or completed checkpoint resume attempts (Resume != Tuning)."""
    if expected_run_id is not None and checkpoint.get("run_id") != expected_run_id:
        raise ValueError(
            f"Resume compatibility mismatch on 'run_id': checkpoint={checkpoint.get('run_id')!r} != {expected_run_id!r}"
        )

    if checkpoint.get("early_stopped", False) or checkpoint.get("early_stopping_state", {}).get("should_stop", False):
        raise ValueError(
            "Cannot resume an already early-stopped run. Start a new tuning run instead."
        )

    ckpt_exp_cfg = checkpoint.get("experiment_config", {})
    ckpt_train = ckpt_exp_cfg.get("training", {})
    cur_train = effective_config.get("training", {})

    checks = [
        ("experiment_id", checkpoint.get("experiment_id"), effective_config["experiment_id"]),
        ("dataset_variant", checkpoint.get("dataset_variant"), effective_config["dataset_variant"]),
        ("split_version", checkpoint.get("split_version"), effective_config["split_version"]),
        ("manifest_sha256", checkpoint.get("manifest_sha256"), manifest_sha256),
        ("class_mapping", checkpoint.get("class_mapping"), effective_config["class_mapping"]),
        ("architecture_config", checkpoint.get("architecture_config"), effective_config["model"]),
        ("use_augmentation", ckpt_exp_cfg.get("use_augmentation"), effective_config["use_augmentation"]),
        ("use_weighted_loss", ckpt_exp_cfg.get("use_weighted_loss"), effective_config["use_weighted_loss"]),
        ("use_weighted_sampler", ckpt_exp_cfg.get("use_weighted_sampler", False), effective_config.get("use_weighted_sampler", False)),
        ("batch_size", ckpt_train.get("batch_size"), cur_train.get("batch_size")),
        ("optimizer", ckpt_train.get("optimizer"), cur_train.get("optimizer")),
        ("use_scheduler", ckpt_train.get("use_scheduler", False), cur_train.get("use_scheduler", False)),
        ("seed", ckpt_train.get("seed"), cur_train.get("seed")),
        ("early_stopping_patience", ckpt_train.get("early_stopping_patience"), cur_train.get("early_stopping_patience")),
        ("selection_metric", ckpt_train.get("selection_metric"), cur_train.get("selection_metric")),
        ("use_amp", ckpt_train.get("use_amp"), cur_train.get("use_amp")),
    ]
    if effective_config.get("use_augmentation"):
        checks.append(("augmentation", ckpt_exp_cfg.get("augmentation"), effective_config.get("augmentation")))

    for field_name, ckpt_val, cur_val in checks:
        if ckpt_val != cur_val:
            raise ValueError(
                f"Resume compatibility mismatch on '{field_name}': checkpoint={ckpt_val!r} != current={cur_val!r}. "
                "Create a new run when changing configuration or hyperparameters."
            )

    for float_field in ("learning_rate", "weight_decay"):
        c_val = ckpt_train.get(float_field, 0.0 if float_field == "weight_decay" else None)
        n_val = cur_train.get(float_field, 0.0 if float_field == "weight_decay" else None)
        if c_val is None or n_val is None or not bool(np.isclose(float(c_val), float(n_val), rtol=1e-9, atol=1e-12)):
            raise ValueError(
                f"Resume compatibility mismatch on '{float_field}': checkpoint={c_val!r} != current={n_val!r}"
            )

    ckpt_norm = checkpoint.get("normalization", {})
    if not (
        np.allclose(ckpt_norm.get("mean", []), normalization["mean"], atol=1e-7)
        and np.allclose(ckpt_norm.get("std", []), normalization["std"], atol=1e-7)
    ):
        raise ValueError("Resume compatibility mismatch on 'normalization' statistics.")

    completed_epoch = int(checkpoint.get("epoch", 0))
    ckpt_epochs = int(ckpt_train.get("epochs", 0))
    cur_epochs = int(cur_train.get("epochs", 0))
    if completed_epoch >= cur_epochs:
        raise ValueError(
            f"Run already reached completed_epoch={completed_epoch} >= target_epochs={cur_epochs}. "
            "Set allow_extend_epochs=True with a higher EPOCHS value (without Cosine scheduler) or start a new run."
        )
    if cur_epochs != ckpt_epochs:
        if not allow_extend_epochs:
            raise ValueError(
                f"Resume compatibility mismatch on 'epochs': checkpoint={ckpt_epochs} != current={cur_epochs}. "
                "Set ALLOW_EXTEND_EPOCHS=True if extending target epochs intentionally."
            )
        if cur_epochs < ckpt_epochs:
            raise ValueError(
                f"Cannot decrease target epochs on resume: checkpoint={ckpt_epochs} -> current={cur_epochs}."
            )
        if cur_train.get("use_scheduler", False):
            raise ValueError(
                "Cannot extend target epochs on resume while use_scheduler=True (CosineAnnealingLR T_max would shift). "
                "Start a new tuning run instead."
            )


def build_checkpoint_metadata(
    run_id: str,
    effective_config: dict[str, Any],
    normalization: dict[str, Any],
    manifest_sha256: str,
    best_epoch: int,
    best_val_metrics: dict[str, Any],
    git_commit_sha: str | None,
    run_tracking: dict[str, Any] | None = None,
    model_complexity: dict[str, Any] | None = None,
    checkpoint_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Build metadata.json adhering to AGENTS.md and README.md repository conventions."""
    payload = {
        "run_id": run_id,
        "experiment_id": effective_config["experiment_id"],
        "preset_name": effective_config["preset_name"],
        "model_name": effective_config["model"]["name"],
        "num_classes": len(effective_config["class_names"]),
        "class_names": effective_config["class_names"],
        "class_to_index": effective_config["class_mapping"],
        "dataset_name": effective_config.get("dataset_name"),
        "dataset_root": effective_config.get("dataset_root_rel_path"),
        "dataset_version": effective_config["dataset_version"],
        "split_identifier": effective_config["split_version"],
        "dataset_variant": effective_config["dataset_variant"],
        "manifest_sha256": manifest_sha256,
        "patch_size": int(effective_config["model"]["image_size"]),
        "feature_configuration": None,
        "feature_order": None,
        "preprocessing_configuration": {
            "color_space": "RGB",
            "pixel_scale": "0_to_1",
            "normalization": {"mean": normalization["mean"], "std": normalization["std"]},
            "use_augmentation": effective_config["use_augmentation"],
            "augmentation": effective_config["augmentation"] if effective_config["use_augmentation"] else None,
        },
        "model_architecture": effective_config["model"],
        "hyperparameters": {
            **effective_config["training"],
            "use_weighted_loss": effective_config["use_weighted_loss"],
            "use_weighted_sampler": effective_config["use_weighted_sampler"],
        },
        "seed": int(effective_config["training"]["seed"]),
        "best_epoch": int(best_epoch),
        "validation_metrics": best_val_metrics,
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": git_commit_sha,
        "library_versions": collect_library_versions(),
    }
    if model_complexity is not None:
        payload["model_complexity"] = dict(model_complexity)
    if checkpoint_size_bytes is not None:
        payload["checkpoint_size_bytes"] = int(checkpoint_size_bytes)
        payload["checkpoint_size_mb"] = round(int(checkpoint_size_bytes) / (1024 * 1024), 4)
    if run_tracking is not None:
        payload["run_tracking"] = dict(run_tracking)
    return payload


def profile_cnn_complexity(
    model: torch.nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 64, 64),
) -> dict[str, Any]:
    """Measure exact PyTorch parameter counts and Conv2d/Linear MACs & FLOPs.

    Convention:
    - 1 MAC = 1 multiply-accumulate operation on Conv2d or Linear weights.
    - FLOPs = 2 * MACs (elementwise BatchNorm, ReLU, Pooling, Dropout excluded).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = int(total_params - trainable_params)

    tracked_types = (
        torch.nn.Conv2d,
        torch.nn.BatchNorm2d,
        torch.nn.MaxPool2d,
        torch.nn.AdaptiveAvgPool2d,
        torch.nn.Linear,
    )
    layers: list[dict[str, Any]] = []
    handles = []
    total_macs = 0

    def _register(name: str, mod: torch.nn.Module) -> None:
        def _hook(m: torch.nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            nonlocal total_macs
            in_shape = tuple(inp[0].shape) if inp else ()
            out_shape = tuple(out.shape)
            params = sum(p.numel() for p in m.parameters())
            macs = 0
            kernel_str = "-"
            stride_str = "-"
            padding_str = "-"
            if isinstance(m, torch.nn.Conv2d):
                _, _, out_h, out_w = out.shape
                k_h, k_w = m.kernel_size
                macs = int(out_h * out_w * m.out_channels * (m.in_channels // m.groups) * k_h * k_w)
                kernel_str = f"{k_h}x{k_w}"
                stride_str = str(m.stride[0] if m.stride[0] == m.stride[1] else m.stride)
                padding_str = str(m.padding[0] if m.padding[0] == m.padding[1] else m.padding)
            elif isinstance(m, torch.nn.Linear):
                macs = int(m.in_features * m.out_features)
            elif isinstance(m, torch.nn.MaxPool2d):
                k = m.kernel_size
                kernel_str = f"{k}x{k}" if isinstance(k, int) else f"{k[0]}x{k[1]}"
                stride_str = str(m.stride)
                padding_str = str(m.padding)
            elif isinstance(m, torch.nn.AdaptiveAvgPool2d):
                kernel_str = f"output={m.output_size}"

            total_macs += macs
            layers.append({
                "layer": name,
                "type": type(m).__name__,
                "input_shape": in_shape,
                "output_shape": out_shape,
                "kernel_size": kernel_str,
                "stride": stride_str,
                "padding": padding_str,
                "parameters": int(params),
                "macs": int(macs),
                "flops": int(2 * macs),
            })

        handles.append(mod.register_forward_hook(_hook))

    was_training = model.training
    device = next(model.parameters()).device
    try:
        model.eval()
        for mod_name, mod in model.named_modules():
            if mod_name and isinstance(mod, tracked_types):
                _register(mod_name, mod)
        dummy = torch.zeros(*input_size, device=device)
        with torch.inference_mode():
            _ = model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return {
        "input_shape": list(input_size),
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "non_trainable_parameters": int(non_trainable_params),
        "total_macs": int(total_macs),
        "total_flops": int(2 * total_macs),
        "convention": "1 MAC = 1 Conv2d/Linear multiply-accumulate; FLOPs = 2 * MACs (BN/ReLU/Pool excluded)",
        "layers": layers,
    }


def compute_hard_surface_and_error_metrics(
    cm: np.ndarray | Sequence[Sequence[int]],
    class_names: Sequence[str],
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Compute binary Hard Surface navigation metrics (IoU/FPR/FNR) and critical confusion counts."""
    mat = np.asarray(cm, dtype=np.int64)
    idx_map = {name: i for i, name in enumerate(class_names)}

    def _pair(src: str, dst: str) -> int:
        if src in idx_map and dst in idx_map:
            return int(mat[idx_map[src], idx_map[dst]])
        return 0

    hs_metrics: dict[str, Any] | None = None
    false_hs_total = 0
    if "hard_surface" in idx_map:
        hs_idx = idx_map["hard_surface"]
        tp = int(mat[hs_idx, hs_idx])
        fp = int(mat[:, hs_idx].sum() - tp)
        fn = int(mat[hs_idx, :].sum() - tp)
        tn = int(mat.sum() - tp - fp - fn)
        false_hs_total = fp

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        patch_iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        hs_metrics = {
            "positive_class": "hard_surface",
            "negative_classes": [c for c in class_names if c != "hard_surface"],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fpr,
            "fnr": fnr,
            "patch_level_iou": patch_iou,
        }

    critical_errors = {
        "gravel_to_mulch": _pair("gravel", "mulch"),
        "hard_surface_to_gravel": _pair("hard_surface", "gravel"),
        "gravel_to_hard_surface": _pair("gravel", "hard_surface"),
        "grass_to_hard_surface": _pair("grass", "hard_surface"),
        "mulch_to_hard_surface": _pair("mulch", "hard_surface"),
        "total_false_hard_surface": int(false_hs_total),
    }
    return hs_metrics, critical_errors


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute unified multi-class metrics, confusion matrices, and Hard Surface safety metrics."""
    labels = list(range(len(class_names)))
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_t, y_p))
    bal_acc = float(balanced_accuracy_score(y_t, y_p))
    macro_p = float(precision_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    macro_r = float(recall_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))

    p_cls = precision_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    r_cls = recall_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    f_cls = f1_score(y_t, y_p, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_t, y_p, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.where(row_sums == 0, 1, row_sums))
    support = cm.sum(axis=1)

    per_class = {
        name: {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1": float(f_cls[idx]),
            "support": int(support[idx]),
        }
        for idx, name in enumerate(class_names)
    }
    report_dict = classification_report(
        y_t, y_p, labels=labels, target_names=list(class_names), output_dict=True, zero_division=0
    )
    hs_metrics, critical_errors = compute_hard_surface_and_error_metrics(cm, class_names)
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "normalized_confusion_matrix": np.round(cm_norm, 6).tolist(),
        "classification_report": report_dict,
        "hard_surface_metrics": hs_metrics,
        "critical_error_counts": critical_errors,
    }


def build_predictions_dataframe(
    metadata_rows: Sequence[dict[str, Any]],
    y_true: Sequence[int],
    probs: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Build Ensemble-compatible prediction DataFrame aligned to canonical class order."""
    probs = np.asarray(probs, dtype=np.float64)
    n_samples = len(metadata_rows)
    if probs.shape != (n_samples, len(class_names)):
        raise ValueError(f"Expected probs shape {(n_samples, len(class_names))}, got {probs.shape}")
    if len(y_true) != n_samples:
        raise ValueError("Length mismatch between metadata_rows and y_true.")
    if n_samples > 0 and not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Predicted probability rows must sum to ~1.0.")

    pred_indices = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    records = []
    for i, meta in enumerate(metadata_rows):
        true_idx = int(y_true[i])
        pred_idx = int(pred_indices[i])
        row = {
            "patch_path": meta["patch_path"],
            "sequence": meta["sequence"],
            "frame": meta["frame"],
            "split": meta["split"],
            "true_label": class_names[true_idx],
            "predicted_label": class_names[pred_idx],
            "true_class_index": true_idx,
            "predicted_class_index": pred_idx,
            "confidence": float(confidences[i]),
        }
        for c_idx, c_name in enumerate(class_names):
            row[f"prob_{c_name}"] = float(probs[i, c_idx])
        records.append(row)
    return pd.DataFrame(records)


def scan_completed_experiments(
    metrics_root: str | Path,
    presets: dict[str, Any],
    class_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Scan saved CNN experiment runs honestly, distinguishing Completed/Interrupted/Failed/Not Run."""
    root = Path(metrics_root)
    recorded_runs: list[dict[str, Any]] = []
    observed_classes: set[str] = set()
    if root.is_dir():
        for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            cfg_file = run_dir / "config.json"
            if not cfg_file.is_file():
                continue
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            val_file = run_dir / "validation_metrics.json"
            summary_file = run_dir / "run_summary.json"
            hist_file = run_dir / "training_history.csv"

            val_data = json.loads(val_file.read_text(encoding="utf-8")) if val_file.is_file() else {}
            summary_data = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}

            # Never infer Completed solely from validation_metrics.json or best_model.pth
            if summary_data and summary_data.get("run_status"):
                run_status = str(summary_data["run_status"])
            elif val_data.get("run_status"):
                run_status = str(val_data["run_status"])
            else:
                run_status = "Unknown (incomplete)"

            epochs_completed = summary_data.get("epochs_completed", val_data.get("epochs_completed"))
            total_time_sec = summary_data.get("total_training_time_sec", val_data.get("total_training_time_sec"))
            total_steps = summary_data.get("total_optimizer_steps", val_data.get("total_optimizer_steps"))
            attempted_steps = summary_data.get("attempted_optimizer_steps", val_data.get("attempted_optimizer_steps"))
            early_stopped = summary_data.get("early_stopped", val_data.get("early_stopped"))
            best_epoch = val_data.get("best_epoch", summary_data.get("best_epoch"))

            hdf = pd.read_csv(hist_file) if hist_file.is_file() else pd.DataFrame()
            if not hdf.empty:
                if epochs_completed is None:
                    epochs_completed = int(hdf["epoch"].iloc[-1])
                if total_time_sec is None and "epoch_duration_sec" in hdf.columns:
                    total_time_sec = float(hdf["epoch_duration_sec"].sum())
                if total_steps is None and "total_optimizer_steps" in hdf.columns:
                    total_steps = int(hdf["total_optimizer_steps"].iloc[-1])
                if attempted_steps is None and "total_attempted_optimizer_steps" in hdf.columns:
                    attempted_steps = int(hdf["total_attempted_optimizer_steps"].iloc[-1])

            best_val_loss = val_data.get("val_loss")
            best_val_acc = val_data.get("accuracy")
            best_val_f1 = val_data.get("macro_f1")

            acc_gap = val_data.get("train_val_acc_gap")
            f1_gap = val_data.get("train_val_macro_f1_gap")
            loss_gap = val_data.get("train_val_loss_gap")
            if (acc_gap is None or f1_gap is None or loss_gap is None) and not hdf.empty and best_epoch is not None:
                best_rows = hdf[hdf["epoch"] == int(best_epoch)]
                if not best_rows.empty:
                    b_row = best_rows.iloc[0]
                    if acc_gap is None and best_val_acc is not None and "train_accuracy" in hdf.columns:
                        acc_gap = float(b_row["train_accuracy"]) - float(best_val_acc)
                    if f1_gap is None and best_val_f1 is not None and "train_macro_f1" in hdf.columns:
                        f1_gap = float(b_row["train_macro_f1"]) - float(best_val_f1)
                    if loss_gap is None and "train_unweighted_loss" in hdf.columns:
                        v_loss_ref = best_val_loss if best_val_loss is not None else (
                            float(b_row["val_loss"]) if "val_loss" in hdf.columns else None
                        )
                        if v_loss_ref is not None:
                            loss_gap = float(v_loss_ref) - float(b_row["train_unweighted_loss"])

            exp_id = cfg_data.get("experiment_id", run_dir.name.split("_")[0])
            preset_name = cfg_data.get("preset_name") or presets.get(exp_id, {}).get("name")
            model_name = (
                cfg_data.get("model", {}).get("name")
                or presets.get(exp_id, {}).get("model", {}).get("name")
                or "custom_cnn"
            )
            per_class = val_data.get("per_class", {})
            if isinstance(per_class, dict):
                observed_classes.update(per_class.keys())

            hs_metrics = val_data.get("hard_surface_metrics")
            crit_errors = val_data.get("critical_error_counts")
            if (hs_metrics is None or crit_errors is None) and "confusion_matrix" in val_data:
                cm_classes = list(class_names) if class_names is not None else list(per_class.keys())
                if len(cm_classes) == len(val_data["confusion_matrix"]):
                    comp_hs, comp_err = compute_hard_surface_and_error_metrics(val_data["confusion_matrix"], cm_classes)
                    if hs_metrics is None:
                        hs_metrics = comp_hs
                    if crit_errors is None:
                        crit_errors = comp_err
            hs_metrics = hs_metrics or {}
            crit_errors = crit_errors or {}

            complexity = val_data.get("model_complexity") or summary_data or {}
            ckpt_bytes = val_data.get("best_checkpoint_size_bytes", summary_data.get("best_checkpoint_size_bytes"))
            ckpt_mb = round(int(ckpt_bytes) / (1024 * 1024), 4) if ckpt_bytes is not None else None

            recorded_runs.append({
                "run_id": run_dir.name,
                "experiment_id": exp_id,
                "model_name": model_name,
                "preset_name": preset_name,
                "run_status": run_status,
                "dataset": cfg_data.get("dataset_variant"),
                "augmentation": cfg_data.get("use_augmentation"),
                "weighted_loss": cfg_data.get("use_weighted_loss"),
                "best_epoch": best_epoch,
                "epochs_completed": epochs_completed,
                "early_stopped": early_stopped,
                "best_val_loss": best_val_loss,
                "best_val_accuracy": best_val_acc,
                "best_val_macro_f1": best_val_f1,
                "balanced_accuracy": val_data.get("balanced_accuracy"),
                "train_val_acc_gap": acc_gap,
                "train_val_macro_f1_gap": f1_gap,
                "train_val_loss_gap": loss_gap,
                "hard_surface_tp": hs_metrics.get("tp"),
                "hard_surface_fp": hs_metrics.get("fp"),
                "hard_surface_fn": hs_metrics.get("fn"),
                "hard_surface_iou": hs_metrics.get("patch_level_iou"),
                "hard_surface_fpr": hs_metrics.get("fpr"),
                "hard_surface_fnr": hs_metrics.get("fnr"),
                "gravel_to_mulch": crit_errors.get("gravel_to_mulch"),
                "hard_surface_to_gravel": crit_errors.get("hard_surface_to_gravel"),
                "gravel_to_hard_surface": crit_errors.get("gravel_to_hard_surface"),
                "grass_to_hard_surface": crit_errors.get("grass_to_hard_surface"),
                "mulch_to_hard_surface": crit_errors.get("mulch_to_hard_surface"),
                "total_parameters": complexity.get("total_parameters"),
                "total_macs": complexity.get("total_macs"),
                "checkpoint_size_mb": ckpt_mb,
                "_per_class": per_class if isinstance(per_class, dict) else {},
                "optimizer_steps_to_best": val_data.get("optimizer_steps_to_best", summary_data.get("optimizer_steps_to_best")),
                "total_optimizer_steps": total_steps,
                "attempted_optimizer_steps": attempted_steps,
                "training_time_to_best_sec": val_data.get("training_time_to_best_sec", summary_data.get("training_time_to_best_sec")),
                "total_training_time_sec": total_time_sec,
            })

    target_classes = list(class_names) if class_names is not None else sorted(observed_classes)
    for run_row in recorded_runs:
        per_class = run_row.pop("_per_class")
        for cls_name in target_classes:
            cls_metrics = per_class.get(cls_name, {}) if isinstance(per_class, dict) else {}
            run_row[f"{cls_name}_precision"] = cls_metrics.get("precision")
            run_row[f"{cls_name}_recall"] = cls_metrics.get("recall")
            run_row[f"{cls_name}_f1"] = cls_metrics.get("f1")

    rows: list[dict[str, Any]] = []
    for exp_id, preset in presets.items():
        matches = [r for r in recorded_runs if r["experiment_id"] == exp_id]
        if matches:
            rows.extend(matches)
        else:
            unrun_row: dict[str, Any] = {
                "run_id": None,
                "experiment_id": exp_id,
                "model_name": preset.get("model", {}).get("name", "custom_cnn"),
                "preset_name": preset.get("name"),
                "run_status": "Not Run",
                "dataset": preset["dataset_variant"],
                "augmentation": preset["use_augmentation"],
                "weighted_loss": preset["use_weighted_loss"],
                "best_epoch": None,
                "epochs_completed": None,
                "early_stopped": None,
                "best_val_loss": None,
                "best_val_accuracy": None,
                "best_val_macro_f1": None,
                "balanced_accuracy": None,
                "train_val_acc_gap": None,
                "train_val_macro_f1_gap": None,
                "train_val_loss_gap": None,
                "hard_surface_tp": None,
                "hard_surface_fp": None,
                "hard_surface_fn": None,
                "hard_surface_iou": None,
                "hard_surface_fpr": None,
                "hard_surface_fnr": None,
                "gravel_to_mulch": None,
                "hard_surface_to_gravel": None,
                "gravel_to_hard_surface": None,
                "grass_to_hard_surface": None,
                "mulch_to_hard_surface": None,
                "total_parameters": None,
                "total_macs": None,
                "checkpoint_size_mb": None,
            }
            for cls_name in target_classes:
                unrun_row[f"{cls_name}_precision"] = None
                unrun_row[f"{cls_name}_recall"] = None
                unrun_row[f"{cls_name}_f1"] = None
            unrun_row.update({
                "optimizer_steps_to_best": None,
                "total_optimizer_steps": None,
                "attempted_optimizer_steps": None,
                "training_time_to_best_sec": None,
                "total_training_time_sec": None,
            })
            rows.append(unrun_row)
    return pd.DataFrame(rows)
