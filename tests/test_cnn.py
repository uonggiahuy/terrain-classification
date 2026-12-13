"""Offline synthetic unit tests for Custom CNN architecture, data, checkpoints, and exports."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

import nbformat
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from src.evaluation.cnn_benchmark import benchmark_cnn_latency
from src.evaluation.cnn_explainability import (
    compare_multiscale_branch_activations,
    compute_gradcam,
    visualize_first_layer_filters,
    visualize_stage_feature_maps,
)
from src.models.cnn import (
    CNNPatchPredictor,
    MSRTerrainCNN,
    MultiScaleStem,
    MultiScaleTerrainCNN,
    ResidualBlock,
    TerrainCNN,
    build_cnn,
)
from src.models.cnn_utils import (
    EarlyStopping,
    LossAccumulator,
    RUGDPatchDataset,
    build_checkpoint_metadata,
    build_cnn_transforms,
    build_predictions_dataframe,
    capture_rng_states,
    compute_class_weights_from_train,
    compute_classification_metrics,
    compute_file_sha256,
    compute_hard_surface_and_error_metrics,
    get_or_compute_train_full_normalization,
    load_and_validate_cnn_manifest,
    load_cnn_checkpoint,
    make_dataloader_generator,
    profile_cnn_complexity,
    resolve_experiment_config,
    restore_rng_states,
    safe_git_sha,
    save_cnn_checkpoint,
    save_json_atomic,
    scan_completed_experiments,
    seed_everything,
    seed_worker,
    validate_evaluation_checkpoint,
    validate_execution_flags,
    validate_resume_compatibility,
)

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAPPING = {"grass": 0, "gravel": 1, "hard_surface": 2, "mulch": 3}
CLASS_NAMES = ["grass", "gravel", "hard_surface", "mulch"]


def make_synthetic_cnn_dataset(base: Path) -> tuple[Path, Path, pd.DataFrame]:
    """Build a synthetic 4-class dataset with logical split v2 != folder split v1."""
    dataset_root = base / "rugd_hard_surface_data"
    rng = np.random.default_rng(42)
    specs = [
        # (folder_split, logical_split, seq, label, orig_label)
        ("val", "train", "creek", "mulch", "mulch"),
        ("train", "train", "park-1", "hard_surface", "concrete"),
        ("train", "train", "park-2", "hard_surface", "asphalt"),
        ("train", "train", "trail-5", "grass", "grass"),
        ("train", "train", "trail-5", "grass", "grass"),
        ("train", "train", "trail-7", "gravel", "gravel"),
        ("train", "val", "trail-4", "grass", "grass"),
        ("val", "val", "park-8", "hard_surface", "asphalt"),
        ("val", "val", "village", "mulch", "mulch"),
        ("train", "test", "trail-3", "gravel", "gravel"),
        ("test", "test", "trail-6", "hard_surface", "concrete"),
    ]
    rows = []
    for i, (folder_split, logical_split, seq, label, orig_label) in enumerate(specs):
        rel_path = f"patches/{folder_split}/{label}/{orig_label}/{seq}/{seq}_{i:05d}_x0_y0.png"
        target = dataset_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        img_arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(img_arr, mode="RGB").save(target)
        rows.append({
            "patch_path": rel_path,
            "split": logical_split,
            "sequence": seq,
            "frame": f"{seq}_{i:05d}",
            "x": 0,
            "y": 0,
            "size": 64,
            "label": label,
            "purity": 0.95,
            "original_label": orig_label,
        })
    df = pd.DataFrame(rows)
    manifest_path = base / "manifest_full.csv"
    df.to_csv(manifest_path, index=False)
    return dataset_root, manifest_path, df


class CNNTests(unittest.TestCase):
    """Verify TerrainCNN pipeline contracts offline without external data."""

    def test_architecture_shapes_params_and_reconstruction(self) -> None:
        """Baseline TerrainCNN matches 94,212 params (4 classes), raw logits, hooks, and build_cnn."""
        seed_everything(42)
        model = TerrainCNN(input_channels=3, num_classes=4, filters=(32, 64, 128), dropout=0.3, image_size=64)
        counts = model.count_parameters()
        self.assertEqual(counts["total_parameters"], 94212)
        self.assertEqual(counts["trainable_parameters"], 94212)
        self.assertEqual(TerrainCNN(num_classes=5).count_parameters()["total_parameters"], 94341)

        shapes = model.inspect_layer_shapes(batch_size=2, device="cpu")
        self.assertEqual(shapes[0]["output_shape"], (2, 3, 64, 64))
        self.assertEqual(shapes[1]["output_shape"], (2, 32, 32, 32))
        self.assertEqual(shapes[2]["output_shape"], (2, 64, 16, 16))
        self.assertEqual(shapes[3]["output_shape"], (2, 128, 8, 8))
        self.assertEqual(shapes[4]["output_shape"], (2, 128, 1, 1))
        self.assertEqual(shapes[-1]["output_shape"], (2, 4))

        x = torch.randn(4, 3, 64, 64)
        logits = model(x)
        self.assertEqual(logits.shape, (4, 4))
        # Forward returns raw logits (not probabilities summing to 1)
        self.assertFalse(torch.allclose(logits.sum(dim=1), torch.ones(4), atol=1e-3))

        fmaps = model.extract_feature_maps(x[:1])
        self.assertEqual(tuple(fmaps["block_1"].shape), (1, 32, 32, 32))
        self.assertEqual(tuple(fmaps["block_3"].shape), (1, 128, 8, 8))

        rebuilt = build_cnn(model.get_architecture_config())
        self.assertEqual(rebuilt.get_architecture_config(), model.get_architecture_config())

    def test_manifest_dataset_normalization_augmentation_and_weights(self) -> None:
        """Dataset respects logical split v2, Train-only norm cache, aug, and class weights."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_root, manifest_path, df = make_synthetic_cnn_dataset(base)
            loaded = load_and_validate_cnn_manifest(manifest_path, dataset_root, CLASS_MAPPING, verify_files=True)
            self.assertEqual(len(loaded), len(df))

            # Leakage rejection: put same sequence 'creek' in both train (row 0) and val (row 1)
            bad_df = loaded.copy()
            bad_df.loc[1, "sequence"] = "creek"
            bad_df.loc[1, "split"] = "val"
            bad_manifest = base / "bad.csv"
            bad_df.to_csv(bad_manifest, index=False)
            with self.assertRaisesRegex(ValueError, "Sequence leakage"):
                load_and_validate_cnn_manifest(bad_manifest, dataset_root, CLASS_MAPPING)

            cache_path = base / "norm_cache.json"
            norm1 = get_or_compute_train_full_normalization(
                manifest_path, dataset_root, cache_path, CLASS_MAPPING,
                compute_full_if_missing=True, num_workers=0, batch_size=4,
            )
            self.assertFalse(norm1["loaded_from_cache"])
            self.assertTrue(norm1["is_official_full_stats"])
            self.assertEqual(norm1["num_train_images"], 6)
            norm2 = get_or_compute_train_full_normalization(
                manifest_path, dataset_root, cache_path, CLASS_MAPPING,
                compute_full_if_missing=True, num_workers=0, batch_size=4,
            )
            self.assertTrue(norm2["loaded_from_cache"])
            np.testing.assert_allclose(norm1["mean"], norm2["mean"])

            train_tf, eval_tf = build_cnn_transforms(norm1["mean"], norm1["std"], use_augmentation=True)
            train_ds = RUGDPatchDataset(loaded, dataset_root, "train", CLASS_MAPPING, transform=train_tf)
            val_ds = RUGDPatchDataset(loaded, dataset_root, "val", CLASS_MAPPING, transform=eval_tf, return_metadata=True)
            self.assertEqual(len(train_ds), 6)
            self.assertEqual(len(val_ds), 3)
            # Logical split v2 puts 'creek' (from patches/val/...) into train
            self.assertIn("patches/val/mulch/mulch/creek/", train_ds.patch_paths[0])

            img_t, target = train_ds[0]
            self.assertEqual(tuple(img_t.shape), (3, 64, 64))
            self.assertEqual(target, CLASS_MAPPING["mulch"])

            # Class weights strictly from train split
            train_only = loaded[loaded["split"] == "train"].reset_index(drop=True)
            weights_t, summary_df = compute_class_weights_from_train(train_only, CLASS_MAPPING)
            self.assertEqual(tuple(weights_t.shape), (4,))
            # grass and hard_surface have 2 train samples vs 1 for gravel/mulch -> lower weights
            self.assertEqual(list(summary_df["class_name"]), CLASS_NAMES)
            self.assertEqual(int(summary_df.loc[summary_df["class_name"] == "hard_surface", "train_samples"].iloc[0]), 2)
            self.assertEqual(int(summary_df.loc[summary_df["class_name"] == "gravel", "train_samples"].iloc[0]), 1)
            self.assertLess(float(weights_t[CLASS_MAPPING["hard_surface"]]), float(weights_t[CLASS_MAPPING["gravel"]]))
            with self.assertRaisesRegex(ValueError, "train"):
                compute_class_weights_from_train(loaded, CLASS_MAPPING)

    def test_presets_checkpoint_resume_metrics_and_predictor(self) -> None:
        """Presets EXP01-EXP04, forward/backward, checkpoint resume guard, and Ensemble CSV work."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))

        expected = {
            "EXP01": ("full", False, False, "full_baseline"),
            "EXP02": ("full", False, True, "full_weighted"),
            "EXP03": ("full", True, False, "full_aug"),
            "EXP04": ("full", True, True, "full_aug_weighted"),
        }
        for exp_id, (variant, aug, w_loss, preset_name) in expected.items():
            eff = resolve_experiment_config(cnn_cfg, ds_cfg, exp_id)
            self.assertEqual((eff["dataset_variant"], eff["use_augmentation"], eff["use_weighted_loss"]), (variant, aug, w_loss))
            self.assertEqual(eff["preset_name"], preset_name)
            self.assertEqual(eff["manifest_rel_path"], "data/rugd_hard_surface_data/manifest.csv")
            self.assertFalse(eff["use_weighted_sampler"])

        bad_cnn_cfg = {**cnn_cfg, "model": {**cnn_cfg["model"], "num_classes": 5}}
        with self.assertRaisesRegex(ValueError, "num_classes"):
            resolve_experiment_config(bad_cnn_cfg, ds_cfg, "EXP01")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_root, manifest_path, df = make_synthetic_cnn_dataset(base)
            norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
            _, eval_tf = build_cnn_transforms(norm["mean"], norm["std"], use_augmentation=False)
            train_ds = RUGDPatchDataset(df, dataset_root, "train", CLASS_MAPPING, transform=eval_tf)
            loader = DataLoader(train_ds, batch_size=3, shuffle=False)

            eff1 = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP01")
            model = build_cnn(eff1["model"])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.CrossEntropyLoss()
            x, y = next(iter(loader))
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            stopper = EarlyStopping(patience=7)
            self.assertTrue(stopper.step(0.55, epoch=1))
            m_sha = compute_file_sha256(manifest_path)
            payload = {
                "run_id": "EXP01_test_run",
                "experiment_id": "EXP01",
                "epoch": 1,
                "best_epoch": 1,
                "best_val_macro_f1": 0.55,
                "model_state_dict": model.state_dict(),
                "architecture_config": model.get_architecture_config(),
                "optimizer_state_dict": opt.state_dict(),
                "early_stopping_state": stopper.state_dict(),
                "class_mapping": CLASS_MAPPING,
                "normalization": norm,
                "dataset_variant": eff1["dataset_variant"],
                "split_version": eff1["split_version"],
                "manifest_sha256": m_sha,
                "experiment_config": eff1,
            }
            ckpt_path = base / "best_model.pth"
            save_cnn_checkpoint(ckpt_path, payload)
            loaded_ckpt = load_cnn_checkpoint(ckpt_path)
            validate_resume_compatibility(loaded_ckpt, eff1, norm, m_sha)

            # Reject mismatched experiment resume
            eff2 = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP02")
            with self.assertRaisesRegex(ValueError, "Resume compatibility mismatch"):
                validate_resume_compatibility(loaded_ckpt, eff2, norm, m_sha)

            # Metrics & metadata & Ensemble prediction DataFrame
            y_true = [0, 1, 2, 3]
            y_pred = [0, 1, 3, 3]
            m = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)
            self.assertEqual(len(m["confusion_matrix"]), 4)
            meta_json = build_checkpoint_metadata("EXP01_test_run", eff1, norm, m_sha, 1, m, None)
            self.assertEqual(meta_json["class_to_index"], CLASS_MAPPING)
            self.assertEqual(meta_json["num_classes"], 4)

            probs = torch.softmax(torch.randn(3, 4), dim=1).numpy()
            meta_rows = [
                {"patch_path": f"p{i}.png", "sequence": "s", "frame": f"f{i}", "split": "val"}
                for i in range(3)
            ]
            pred_df = build_predictions_dataframe(meta_rows, [0, 2, 3], probs, CLASS_NAMES)
            self.assertEqual(
                list(pred_df.columns),
                ["patch_path", "sequence", "frame", "split", "true_label", "predicted_label",
                 "true_class_index", "predicted_class_index", "confidence",
                 "prob_grass", "prob_gravel", "prob_hard_surface", "prob_mulch"],
            )
            np.testing.assert_allclose(pred_df[[f"prob_{c}" for c in CLASS_NAMES]].sum(axis=1), 1.0, atol=1e-5)

            # Standardized CNNPatchPredictor adapter
            predictor = CNNPatchPredictor.from_checkpoint(ckpt_path, device="cpu")
            res = predictor.predict_patch(np.zeros((64, 64, 3), dtype=np.uint8))
            self.assertIn(res["predicted_class"], CLASS_NAMES)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=5)

            # Unrun comparison table reports 'Not Run' cleanly
            comp = scan_completed_experiments(base / "nonexistent_metrics", cnn_cfg["experiment_presets"], class_names=CLASS_NAMES)
            self.assertEqual(list(comp["run_status"]), ["Not Run"] * len(cnn_cfg["experiment_presets"]))
            self.assertIn("hard_surface_recall", comp.columns)

    def test_weighted_loss_aggregation_exact_equivalence(self) -> None:
        """LossAccumulator matches full-epoch weighted CrossEntropy across variable batch sizes."""
        rng = torch.Generator().manual_seed(123)
        weights = torch.tensor([0.52, 1.08, 1.69, 0.71], dtype=torch.float32)
        crit_weighted = nn.CrossEntropyLoss(weight=weights)
        crit_unweighted = nn.CrossEntropyLoss()

        # Deliberately skewed batch sizes and class distributions
        batches = [
            (torch.randn(5, 4, generator=rng), torch.tensor([2, 2, 2, 0, 2])),
            (torch.randn(13, 4, generator=rng), torch.tensor([0, 0, 0, 0, 0, 0, 1, 0, 0, 3, 0, 0, 0])),
            (torch.randn(2, 4, generator=rng), torch.tensor([0, 3])),
            (torch.randn(11, 4, generator=rng), torch.tensor([1, 1, 2, 3, 0, 0, 1, 3, 0, 1, 2])),
        ]
        w_acc = LossAccumulator()
        u_acc = LossAccumulator()
        naive_w_num = 0.0
        total_n = 0
        for logits, targets in batches:
            w_acc.update(float(crit_weighted(logits, targets).item()), targets, class_weights=weights)
            u_acc.update(float(crit_unweighted(logits, targets).item()), targets, class_weights=None)
            naive_w_num += float(crit_weighted(logits, targets).item()) * len(targets)
            total_n += len(targets)

        all_logits = torch.cat([b[0] for b in batches], dim=0)
        all_targets = torch.cat([b[1] for b in batches], dim=0)
        exact_w = float(crit_weighted(all_logits, all_targets).item())
        exact_u = float(crit_unweighted(all_logits, all_targets).item())
        naive_w = naive_w_num / total_n

        self.assertAlmostEqual(w_acc.compute(), exact_w, places=6)
        self.assertAlmostEqual(u_acc.compute(), exact_u, places=6)
        # Prove naive batch-size weighting is biased on skewed weighted batches
        self.assertGreater(abs(naive_w - exact_w), 1e-2)

    def test_yaml_single_source_of_truth_none_overrides(self) -> None:
        """None overrides in notebook must defer cleanly to configs/cnn.yaml baseline values."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
        none_overrides = {
            k: None for k in (
                "epochs", "batch_size", "learning_rate", "early_stopping_patience",
                "seed", "filters", "dropout", "use_amp", "num_workers",
                "use_scheduler", "weight_decay",
            )
        }
        eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP01", overrides=none_overrides)
        self.assertEqual(eff["training"]["epochs"], 30)
        self.assertEqual(eff["training"]["batch_size"], 64)
        self.assertEqual(eff["training"]["learning_rate"], 0.001)
        self.assertEqual(eff["training"]["early_stopping_patience"], 7)
        self.assertEqual(eff["training"]["seed"], 42)
        self.assertEqual(eff["training"]["use_amp"], True)
        self.assertEqual(eff["training"]["num_workers"], 4)
        self.assertEqual(eff["model"]["filters"], [32, 64, 128])
        self.assertEqual(eff["model"]["dropout"], 0.3)

        eff_ov = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP01", overrides={**none_overrides, "epochs": 15, "dropout": 0.4})
        self.assertEqual(eff_ov["training"]["epochs"], 15)
        self.assertEqual(eff_ov["model"]["dropout"], 0.4)
        self.assertEqual(eff_ov["training"]["batch_size"], 64)

    def test_checkpoint_resume_roundtrip_and_cuda_rng_safety(self) -> None:
        """Save checkpoint atomically, load with target device map_location, restore RNG & step."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
        eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP04")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_on = device.type == "cuda"

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_root, manifest_path, df = make_synthetic_cnn_dataset(base)
            m_sha = compute_file_sha256(manifest_path)
            norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
            _, eval_tf = build_cnn_transforms(norm["mean"], norm["std"], use_augmentation=False)
            ds = RUGDPatchDataset(df, dataset_root, "train", CLASS_MAPPING, transform=eval_tf)
            loader = DataLoader(ds, batch_size=3, shuffle=False)

            seed_everything(42)
            model1 = build_cnn(eff["model"]).to(device)
            opt1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=10)
            scaler1 = torch.amp.GradScaler("cuda", enabled=amp_on)
            crit = nn.CrossEntropyLoss()
            stopper1 = EarlyStopping(patience=7)

            model1.train()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    loss = crit(model1(x), y)
                scaler1.scale(loss).backward()
                scaler1.step(opt1)
                scaler1.update()
            sched1.step()
            stopper1.step(0.42, epoch=1)

            ckpt_path = base / "last_model.pth"
            payload = {
                "run_id": "EXP04_resume_smoke",
                "experiment_id": "EXP04",
                "epoch": 1,
                "best_epoch": 1,
                "best_val_macro_f1": 0.42,
                "total_optimizer_steps": 2,
                "attempted_optimizer_steps": 2,
                "cumulative_train_sec": 1.25,
                "model_state_dict": model1.state_dict(),
                "architecture_config": model1.get_architecture_config(),
                "optimizer_state_dict": opt1.state_dict(),
                "scheduler_state_dict": sched1.state_dict(),
                "scaler_state_dict": scaler1.state_dict(),
                "early_stopping_state": stopper1.state_dict(),
                "class_mapping": CLASS_MAPPING,
                "normalization": norm,
                "dataset_variant": eff["dataset_variant"],
                "split_version": eff["split_version"],
                "manifest_sha256": m_sha,
                "experiment_config": eff,
                "rng_states": capture_rng_states(),
                "history": [{"epoch": 1, "val_macro_f1": 0.42}],
            }
            save_cnn_checkpoint(ckpt_path, payload)

            # Brand new model/optimizer/scheduler/scaler/stopper; load directly onto device (tests CUDA map_location)
            model2 = build_cnn(eff["model"]).to(device)
            opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
            scaler2 = torch.amp.GradScaler("cuda", enabled=amp_on)
            stopper2 = EarlyStopping(patience=7)

            loaded = load_cnn_checkpoint(ckpt_path, map_location=device)
            validate_resume_compatibility(loaded, eff, norm, m_sha)
            model2.load_state_dict(loaded["model_state_dict"])
            opt2.load_state_dict(loaded["optimizer_state_dict"])
            sched2.load_state_dict(loaded["scheduler_state_dict"])
            scaler2.load_state_dict(loaded["scaler_state_dict"])
            stopper2.load_state_dict(loaded["early_stopping_state"])
            restore_rng_states(loaded["rng_states"])

            self.assertEqual(loaded["epoch"], 1)
            self.assertEqual(len(loaded["history"]), 1)
            first_param = next(iter(opt2.state.values()))
            prev_step = int(first_param["step"].item())

            # Execute one resumed optimizer update
            x, y = next(iter(loader))
            x, y = x.to(device), y.to(device)
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_on):
                loss2 = crit(model2(x), y)
            scaler2.scale(loss2).backward()
            scaler2.step(opt2)
            scaler2.update()
            sched2.step()
            new_step = int(next(iter(opt2.state.values()))["step"].item())
            self.assertEqual(new_step, prev_step + 1)

    def test_experiment_tracking_statuses_and_comparison(self) -> None:
        """Scanner must distinguish Completed, Interrupted, Failed, Unknown, and Not Run honestly."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            mroot = Path(tmp)
            # EXP01: Completed with distinct to_best vs total time/steps + training_history gap
            r1 = mroot / "EXP01_run1"
            save_json_atomic(r1 / "config.json", {"experiment_id": "EXP01", "preset_name": "full_baseline", "dataset_variant": "full", "use_augmentation": False, "use_weighted_loss": False})
            save_json_atomic(r1 / "validation_metrics.json", {
                "best_epoch": 5, "val_loss": 0.412, "accuracy": 0.80, "macro_f1": 0.70, "balanced_accuracy": 0.71,
                "per_class": {
                    "grass": {"precision": 0.90, "recall": 0.91, "f1": 0.905},
                    "gravel": {"precision": 0.75, "recall": 0.65, "f1": 0.696},
                    "hard_surface": {"precision": 0.85, "recall": 0.50, "f1": 0.630},
                    "mulch": {"precision": 0.62, "recall": 0.60, "f1": 0.610},
                },
                "optimizer_steps_to_best": 6205, "training_time_to_best_sec": 50.0,
            })
            pd.DataFrame([{
                "epoch": 5, "train_unweighted_loss": 0.250, "val_loss": 0.412,
                "train_accuracy": 0.89, "val_accuracy": 0.80,
                "train_macro_f1": 0.82, "val_macro_f1": 0.70,
                "epoch_duration_sec": 10.0,
            }]).to_csv(r1 / "training_history.csv", index=False)
            save_json_atomic(r1 / "run_summary.json", {
                "run_status": "Completed", "best_epoch": 5, "epochs_completed": 12, "early_stopped": True,
                "optimizer_steps_to_best": 6205, "total_optimizer_steps": 14892, "attempted_optimizer_steps": 14895,
                "training_time_to_best_sec": 50.0, "total_training_time_sec": 120.5,
            })

            # EXP02: Interrupted mid-run
            r2 = mroot / "EXP02_run1"
            save_json_atomic(r2 / "config.json", {"experiment_id": "EXP02", "preset_name": "full_weighted", "dataset_variant": "full", "use_augmentation": False, "use_weighted_loss": True})
            save_json_atomic(r2 / "run_summary.json", {"run_status": "Interrupted", "epochs_completed": 3, "total_training_time_sec": 15.0, "total_optimizer_steps": 1602})

            # EXP03: Has validation_metrics.json + config.json but NO run_summary.json -> NOT Completed
            r3 = mroot / "EXP03_run1"
            save_json_atomic(r3 / "config.json", {"experiment_id": "EXP03", "preset_name": "full_aug", "dataset_variant": "full", "use_augmentation": True, "use_weighted_loss": False})
            save_json_atomic(r3 / "validation_metrics.json", {"best_epoch": 2, "accuracy": 0.75, "macro_f1": 0.62, "balanced_accuracy": 0.63, "per_class": {}})

            df = scan_completed_experiments(mroot, cnn_cfg["experiment_presets"], class_names=CLASS_NAMES).set_index("experiment_id")
            self.assertEqual(df.loc["EXP01", "run_status"], "Completed")
            self.assertEqual(df.loc["EXP01", "preset_name"], "full_baseline")
            self.assertAlmostEqual(float(df.loc["EXP01", "best_val_loss"]), 0.412)
            self.assertAlmostEqual(float(df.loc["EXP01", "train_val_acc_gap"]), 0.09)
            self.assertAlmostEqual(float(df.loc["EXP01", "train_val_macro_f1_gap"]), 0.12)
            self.assertAlmostEqual(float(df.loc["EXP01", "train_val_loss_gap"]), 0.162)
            self.assertAlmostEqual(float(df.loc["EXP01", "gravel_recall"]), 0.65)
            self.assertAlmostEqual(float(df.loc["EXP01", "hard_surface_precision"]), 0.85)
            self.assertAlmostEqual(float(df.loc["EXP01", "hard_surface_recall"]), 0.50)
            self.assertAlmostEqual(float(df.loc["EXP01", "hard_surface_f1"]), 0.630)
            self.assertEqual(df.loc["EXP01", "epochs_completed"], 12)
            self.assertEqual(df.loc["EXP01", "total_optimizer_steps"], 14892)
            self.assertEqual(df.loc["EXP01", "attempted_optimizer_steps"], 14895)
            self.assertAlmostEqual(float(df.loc["EXP01", "total_training_time_sec"]), 120.5)
            self.assertEqual(df.loc["EXP02", "run_status"], "Interrupted")
            self.assertEqual(df.loc["EXP03", "run_status"], "Unknown (incomplete)")
            self.assertEqual(df.loc["EXP04", "run_status"], "Not Run")

    def test_evaluation_safety_guards(self) -> None:
        """Execution flag conflicts and tampered evaluation checkpoints must raise ValueError."""
        with self.assertRaises(ValueError):
            validate_execution_flags(True, True, False, None)
        with self.assertRaises(ValueError):
            validate_execution_flags(False, False, True, "EXP01_run")
        with self.assertRaises(ValueError):
            validate_execution_flags(True, False, True, None)
        validate_execution_flags(False, True, False, None)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _, manifest_path, _ = make_synthetic_cnn_dataset(base)
            m_sha = compute_file_sha256(manifest_path)
            ds_cfg = {
                "class_mapping": CLASS_MAPPING,
                "split": {"canonical_identifier": "rugd_seq_split_v2"},
                "cnn_variants": {"full": {"manifest": "manifest_full.csv"}},
            }
            ckpt = {
                "run_id": "EXP01_ok",
                "model_state_dict": {},
                "architecture_config": {"name": "custom_cnn"},
                "class_mapping": CLASS_MAPPING,
                "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
                "dataset_variant": "full",
                "split_version": "rugd_seq_split_v2",
                "manifest_sha256": m_sha,
            }
            meta_path = base / "metadata.json"
            save_json_atomic(meta_path, {
                "run_id": "EXP01_ok",
                "class_to_index": CLASS_MAPPING,
                "split_identifier": "rugd_seq_split_v2",
                "manifest_sha256": m_sha,
            })
            info = validate_evaluation_checkpoint(ckpt, "EXP01_ok", ds_cfg, base, metadata_path=meta_path)
            self.assertEqual(info["dataset_variant"], "full")

            with self.assertRaisesRegex(ValueError, "run_id mismatch"):
                validate_evaluation_checkpoint(ckpt, "EXP01_wrong", ds_cfg, base, metadata_path=meta_path)
            bad_ckpt = {**ckpt, "manifest_sha256": "deadbeef"}
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_evaluation_checkpoint(bad_ckpt, "EXP01_ok", ds_cfg, base)

    def test_fit_integration_checkpoint_history_and_resume_consistency(self) -> None:
        """Execute real notebook fit(): 2 epochs -> interrupt -> resume -> epoch 3."""
        nb = nbformat.read(ROOT / "src/training/train_cnn.ipynb", as_version=4)
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))

        # Load the exact notebook definitions of train_one_epoch, validate_one_epoch, make_run_directories, fit
        ns: dict = {
            "Any": __import__("typing").Any,
            "DataLoader": DataLoader,
            "EarlyStopping": EarlyStopping,
            "LossAccumulator": LossAccumulator,
            "Path": Path,
            "PROJECT_ROOT": ROOT,
            "build_checkpoint_metadata": build_checkpoint_metadata,
            "capture_rng_states": capture_rng_states,
            "cnn_yaml_config": cnn_cfg,
            "compute_classification_metrics": compute_classification_metrics,
            "datetime": __import__("datetime").datetime,
            "nn": nn,
            "np": np,
            "pd": pd,
            "restore_rng_states": restore_rng_states,
            "safe_git_sha": safe_git_sha,
            "save_cnn_checkpoint": save_cnn_checkpoint,
            "save_json_atomic": save_json_atomic,
            "time": __import__("time"),
            "timezone": __import__("datetime").timezone,
            "torch": torch,
            "tqdm": lambda it, **_kw: it,
        }
        exec(compile(nb.cells[28].source, "train_cnn.ipynb:cell28", "exec"), ns)
        exec(compile(nb.cells[30].source, "train_cnn.ipynb:cell30", "exec"), ns)
        fit_fn = ns["fit"]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_on = device.type == "cuda"
        eff = resolve_experiment_config(
            cnn_cfg, ds_cfg, "EXP01",
            overrides={"epochs": 3, "batch_size": 3, "early_stopping_patience": 7, "seed": 42, "num_workers": 0},
        )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_root, manifest_path, df = make_synthetic_cnn_dataset(base)
            m_sha = compute_file_sha256(manifest_path)
            norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
            _, eval_tf = build_cnn_transforms(norm["mean"], norm["std"], use_augmentation=False)
            tr_ds = RUGDPatchDataset(df, dataset_root, "train", CLASS_MAPPING, transform=eval_tf)
            va_ds = RUGDPatchDataset(df, dataset_root, "val", CLASS_MAPPING, transform=eval_tf)

            class InterruptOnThirdEpochLoader:
                def __init__(self, inner: DataLoader) -> None:
                    self.inner = inner
                    self.calls = 0

                def __iter__(self):
                    self.calls += 1
                    if self.calls == 3:
                        raise KeyboardInterrupt("Simulated interrupt before epoch 3")
                    return iter(self.inner)

                def __len__(self) -> int:
                    return len(self.inner)

            gen1 = make_dataloader_generator(42)
            tr_loader = DataLoader(tr_ds, batch_size=3, shuffle=True, num_workers=0, generator=gen1, worker_init_fn=seed_worker)
            va_loader = DataLoader(va_ds, batch_size=3, shuffle=False, num_workers=0)
            interrupt_loader = InterruptOnThirdEpochLoader(tr_loader)

            run_id = "EXP01_fit_integration_test"
            run_dirs = {
                "ckpt": base / "checkpoints" / run_id,
                "metrics": base / "metrics" / run_id,
                "figures": base / "figures" / run_id,
                "predictions": base / "predictions" / run_id,
            }
            for d in run_dirs.values():
                d.mkdir(parents=True)

            seed_everything(42)
            model1 = build_cnn(eff["model"]).to(device)
            opt1 = torch.optim.Adam(model1.parameters(), lr=eff["training"]["learning_rate"])
            scaler1 = torch.amp.GradScaler("cuda", enabled=amp_on)
            crit = nn.CrossEntropyLoss()

            with self.assertRaises(KeyboardInterrupt):
                fit_fn(
                    model=model1, train_loader=interrupt_loader, val_loader=va_loader,
                    criterion_train=crit, criterion_eval=crit, optimizer=opt1, scaler=scaler1,
                    device=device, effective_config=eff, norm_stats=norm, manifest_sha256=m_sha,
                    run_dirs=run_dirs, run_id=run_id, scheduler=None, resume_checkpoint=None,
                    train_generator=gen1,
                )

            # Verify interrupted checkpoint and history at epoch 2
            summary_mid = json.loads((run_dirs["metrics"] / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_mid["run_status"], "Interrupted")
            self.assertEqual(summary_mid["epochs_completed"], 2)
            last_ckpt = load_cnn_checkpoint(run_dirs["ckpt"] / "last_model.pth", map_location=device)
            self.assertEqual(last_ckpt["epoch"], 2)
            self.assertEqual(len(last_ckpt["history"]), 2)
            self.assertEqual([r["epoch"] for r in last_ckpt["history"]], [1, 2])
            self.assertAlmostEqual(last_ckpt["cumulative_train_sec"], summary_mid["total_training_time_sec"], places=7)
            self.assertIsNotNone(last_ckpt["dataloader_generator_state"])
            self.assertEqual(last_ckpt["dataloader_generator_state"].device.type, "cpu")
            hist_mid_df = pd.read_csv(run_dirs["metrics"] / "training_history.csv")
            self.assertEqual(hist_mid_df["epoch"].tolist(), [1, 2])

            # Resume in a brand-new model/optimizer/scaler/generator and run epoch 3
            model2 = build_cnn(eff["model"]).to(device)
            opt2 = torch.optim.Adam(model2.parameters(), lr=eff["training"]["learning_rate"])
            scaler2 = torch.amp.GradScaler("cuda", enabled=amp_on)
            gen2 = make_dataloader_generator(999)
            validate_resume_compatibility(last_ckpt, eff, norm, m_sha, expected_run_id=run_id)

            hist_final_df, summary_final = fit_fn(
                model=model2, train_loader=tr_loader, val_loader=va_loader,
                criterion_train=crit, criterion_eval=crit, optimizer=opt2, scaler=scaler2,
                device=device, effective_config=eff, norm_stats=norm, manifest_sha256=m_sha,
                run_dirs=run_dirs, run_id=run_id, scheduler=None, resume_checkpoint=last_ckpt,
                train_generator=gen2,
            )

            self.assertEqual(summary_final["run_status"], "Completed")
            self.assertEqual(summary_final["epochs_completed"], 3)
            self.assertEqual(hist_final_df["epoch"].tolist(), [1, 2, 3])
            disk_hist_df = pd.read_csv(run_dirs["metrics"] / "training_history.csv")
            self.assertEqual(disk_hist_df["epoch"].tolist(), [1, 2, 3])

            last_final = load_cnn_checkpoint(run_dirs["ckpt"] / "last_model.pth", map_location="cpu")
            self.assertEqual([r["epoch"] for r in last_final["history"]], [1, 2, 3])
            self.assertEqual(last_final["total_optimizer_steps"], 3 * len(tr_loader))
            self.assertEqual(summary_final["total_optimizer_steps"], 3 * len(tr_loader))
            self.assertAlmostEqual(last_final["cumulative_train_sec"], summary_final["total_training_time_sec"], places=7)
            self.assertEqual(last_final["early_stopping_state"]["best_epoch"], summary_final["best_epoch"])

            # Completed run cannot be resumed without explicit extension
            with self.assertRaisesRegex(ValueError, "already reached"):
                validate_resume_compatibility(last_final, eff, norm, m_sha, expected_run_id=run_id)

    def test_fair_initial_weights_across_exp01_to_exp04(self) -> None:
        """Initial TerrainCNN weights must match bit-for-bit across EXP01-EXP04 with same seed."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dataset_root, manifest_path, df = make_synthetic_cnn_dataset(base)
            cache_path = base / "norm_cache.json"
            state_dicts = {}

            for idx, exp_id in enumerate(["EXP01", "EXP02", "EXP03", "EXP04"]):
                eff = resolve_experiment_config(cnn_cfg, ds_cfg, exp_id)
                seed_everything(eff["training"]["seed"])

                # Simulate normalization (cache miss on EXP01, cache hit on EXP02-04) + RNG-consuming previews
                saved = capture_rng_states()
                try:
                    norm = get_or_compute_train_full_normalization(
                        manifest_path, dataset_root, cache_path, CLASS_MAPPING,
                        compute_full_if_missing=True, num_workers=0, batch_size=3,
                    )
                    train_tf, _ = build_cnn_transforms(norm["mean"], norm["std"], use_augmentation=eff["use_augmentation"])
                    ds = RUGDPatchDataset(df, dataset_root, "train", CLASS_MAPPING, transform=train_tf)
                    # Consume extra RNG during inspection/preview differently per experiment
                    for _ in range(idx + 1):
                        _ = ds[0]
                        _ = random.random()
                        _ = torch.rand(4)
                finally:
                    restore_rng_states(saved)

                # Re-seed immediately before model creation (exact pattern in train_cnn.ipynb Cell 22)
                seed_everything(eff["training"]["seed"])
                model = build_cnn(eff["model"])
                state_dicts[exp_id] = {k: v.clone() for k, v in model.state_dict().items()}

            ref = state_dicts["EXP01"]
            for exp_id in ("EXP02", "EXP03", "EXP04"):
                for param_name, tensor in ref.items():
                    self.assertTrue(
                        torch.equal(tensor, state_dicts[exp_id][param_name]),
                        f"Initial weight mismatch for {exp_id} parameter {param_name}",
                    )

    def test_strengthened_resume_compatibility_matrix(self) -> None:
        """validate_resume_compatibility rejects hyperparameter/runtime tuning changes and handles epoch extension safely."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
        eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03")
        norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
        m_sha = "abc123"
        base_ckpt = {
            "run_id": "EXP03_run1",
            "experiment_id": "EXP03",
            "epoch": 5,
            "early_stopped": False,
            "early_stopping_state": {"should_stop": False},
            "dataset_variant": eff["dataset_variant"],
            "split_version": eff["split_version"],
            "manifest_sha256": m_sha,
            "class_mapping": eff["class_mapping"],
            "architecture_config": eff["model"],
            "normalization": norm,
            "experiment_config": eff,
        }

        # Valid resume passes
        validate_resume_compatibility(base_ckpt, eff, norm, m_sha, expected_run_id="EXP03_run1")

        # Mismatches on training hyperparameters/runtime configs
        bad_overrides = [
            {"learning_rate": 0.0005},
            {"batch_size": 32},
            {"use_scheduler": True},
            {"weight_decay": 1e-4},
            {"use_amp": False},
            {"seed": 99},
            {"early_stopping_patience": 10},
            {"use_weighted_sampler": True},
        ]
        for ov in bad_overrides:
            bad_eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03", overrides=ov)
            with self.subTest(override=ov), self.assertRaisesRegex(ValueError, "Resume compatibility mismatch"):
                validate_resume_compatibility(base_ckpt, bad_eff, norm, m_sha, expected_run_id="EXP03_run1")

        # Augmentation config drift rejected
        aug_eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03")
        aug_eff["augmentation"]["rotation_degrees"] = 25
        with self.assertRaisesRegex(ValueError, "augmentation"):
            validate_resume_compatibility(base_ckpt, aug_eff, norm, m_sha, expected_run_id="EXP03_run1")

        # Already early-stopped run rejected
        stopped_ckpt = {**base_ckpt, "early_stopped": True}
        with self.assertRaisesRegex(ValueError, "early-stopped"):
            validate_resume_compatibility(stopped_ckpt, eff, norm, m_sha, expected_run_id="EXP03_run1")

        # Extending epochs requires allow_extend_epochs=True and use_scheduler=False
        ext_eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03", overrides={"epochs": 40})
        with self.assertRaisesRegex(ValueError, "ALLOW_EXTEND_EPOCHS"):
            validate_resume_compatibility(base_ckpt, ext_eff, norm, m_sha, expected_run_id="EXP03_run1", allow_extend_epochs=False)
        validate_resume_compatibility(base_ckpt, ext_eff, norm, m_sha, expected_run_id="EXP03_run1", allow_extend_epochs=True)

        # Cannot extend epochs if scheduler=True
        sched_eff = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03", overrides={"epochs": 40, "use_scheduler": True})
        sched_ckpt = {**base_ckpt, "experiment_config": resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03", overrides={"use_scheduler": True})}
        with self.assertRaisesRegex(ValueError, "use_scheduler=True"):
            validate_resume_compatibility(sched_ckpt, sched_eff, norm, m_sha, expected_run_id="EXP03_run1", allow_extend_epochs=True)

    def test_multiscale_and_msr_architectures_shapes_params_macs_gradients(self) -> None:
        """EXP05 MultiScaleTerrainCNN and EXP06 MSRTerrainCNN pass shapes, params, MACs, and AMP backward."""
        # Reusable MultiScaleStem & ResidualBlock checks (projection + identity shortcuts)
        stem = MultiScaleStem(in_channels=3, branch_channels=(16, 8, 8), use_pool=True)
        self.assertEqual(tuple(stem(torch.randn(1, 3, 64, 64)).shape), (1, 32, 32, 32))
        branch_acts = stem.extract_branch_activations(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(branch_acts["branch_3x3"].shape), (2, 16, 64, 64))
        self.assertEqual(tuple(branch_acts["branch_5x5"].shape), (2, 8, 64, 64))
        self.assertEqual(tuple(branch_acts["branch_7x7"].shape), (2, 8, 64, 64))

        res_proj = ResidualBlock(in_channels=48, out_channels=64, pool=True)
        self.assertIsInstance(res_proj.shortcut, nn.Sequential)
        self.assertEqual(tuple(res_proj(torch.randn(2, 48, 32, 32)).shape), (2, 64, 16, 16))
        res_id = ResidualBlock(in_channels=64, out_channels=64, pool=False)
        self.assertIsInstance(res_id.shortcut, nn.Identity)
        self.assertEqual(tuple(res_id(torch.randn(2, 64, 16, 16)).shape), (2, 64, 16, 16))

        expected_params = {
            "custom_cnn": 94212,
            "multiscale_cnn": 95524,
            "msr_terrain_cnn": 302708,
        }
        models = {
            "custom_cnn": TerrainCNN(num_classes=4),
            "multiscale_cnn": MultiScaleTerrainCNN(num_classes=4),
            "msr_terrain_cnn": MSRTerrainCNN(num_classes=4),
        }
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_on = device.type == "cuda"

        for name, mod in models.items():
            with self.subTest(arch=name):
                comp = profile_cnn_complexity(mod, input_size=(1, 3, 64, 64))
                self.assertEqual(comp["total_parameters"], expected_params[name])
                self.assertEqual(comp["trainable_parameters"], expected_params[name])
                self.assertEqual(comp["non_trainable_parameters"], 0)
                self.assertGreater(comp["total_macs"], 0)
                self.assertEqual(comp["total_flops"], 2 * comp["total_macs"])

                rebuilt = build_cnn(mod.get_architecture_config())
                self.assertEqual(rebuilt.get_architecture_config(), mod.get_architecture_config())

                # Test B=1 and B=4 on CPU
                for bs in (1, 4):
                    logits = mod(torch.randn(bs, 3, 64, 64))
                    self.assertEqual(tuple(logits.shape), (bs, 4))
                    self.assertTrue(torch.isfinite(logits).all())
                    self.assertFalse(torch.allclose(logits.sum(dim=1), torch.ones(bs), atol=1e-3))

                # Test forward + backward on target device (CUDA+AMP when available)
                dev_mod = build_cnn(mod.get_architecture_config()).to(device)
                opt = torch.optim.Adam(dev_mod.parameters(), lr=1e-3)
                scaler = torch.amp.GradScaler("cuda", enabled=amp_on)
                crit = nn.CrossEntropyLoss()
                x = torch.randn(4, 3, 64, 64, device=device)
                y = torch.tensor([0, 1, 2, 3], device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    out = dev_mod(x)
                    loss = crit(out, y)
                self.assertTrue(torch.isfinite(loss))
                scaler.scale(loss).backward()
                for p_name, p in dev_mod.named_parameters():
                    self.assertIsNotNone(p.grad, f"Missing gradient on {p_name}")
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite gradient on {p_name}")
                scaler.step(opt)
                scaler.update()

    def test_exp05_exp06_presets_checkpoint_roundtrip_and_resume(self) -> None:
        """EXP05 and EXP06 inherit EXP03 training setup, round-trip checkpoints, and guard resume."""
        cnn_cfg = yaml.safe_load((ROOT / "configs/cnn.yaml").read_text(encoding="utf-8"))
        ds_cfg = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
        eff3 = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP03")
        eff5 = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP05")
        eff6 = resolve_experiment_config(cnn_cfg, ds_cfg, "EXP06")

        for eff, expected_name in ((eff5, "multiscale_cnn"), (eff6, "msr_terrain_cnn")):
            self.assertEqual(eff["model"]["name"], expected_name)
            self.assertEqual(eff["dataset_variant"], "full")
            self.assertTrue(eff["use_augmentation"])
            self.assertFalse(eff["use_weighted_loss"])
            self.assertFalse(eff["use_weighted_sampler"])
            self.assertEqual(eff["training"], eff3["training"])
            self.assertEqual(eff["augmentation"], eff3["augmentation"])
            built = build_cnn(eff["model"])
            self.assertEqual(built.get_architecture_config(), eff["model"])

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _, manifest_path, _ = make_synthetic_cnn_dataset(base)
            m_sha = compute_file_sha256(manifest_path)
            norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}

            for exp_id, eff in (("EXP05", eff5), ("EXP06", eff6)):
                model = build_cnn(eff["model"])
                ckpt_payload = {
                    "run_id": f"{exp_id}_test",
                    "experiment_id": exp_id,
                    "epoch": 1,
                    "early_stopped": False,
                    "early_stopping_state": {"should_stop": False},
                    "model_state_dict": model.state_dict(),
                    "architecture_config": model.get_architecture_config(),
                    "class_mapping": CLASS_MAPPING,
                    "normalization": norm,
                    "dataset_variant": "full",
                    "split_version": eff["split_version"],
                    "manifest_sha256": m_sha,
                    "experiment_config": eff,
                }
                ckpt_path = base / f"{exp_id}.pth"
                save_cnn_checkpoint(ckpt_path, ckpt_payload)
                loaded = load_cnn_checkpoint(ckpt_path)
                validate_resume_compatibility(loaded, eff, norm, m_sha, expected_run_id=f"{exp_id}_test")
                other = eff6 if exp_id == "EXP05" else eff5
                with self.assertRaisesRegex(ValueError, "Resume compatibility mismatch"):
                    validate_resume_compatibility(loaded, other, norm, m_sha)

                predictor = CNNPatchPredictor.from_checkpoint(ckpt_path, device="cpu")
                res = predictor.predict_patch(np.zeros((64, 64, 3), dtype=np.uint8))
                self.assertIn(res["predicted_class"], CLASS_NAMES)
                self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=5)

    def test_hard_surface_metrics_and_critical_errors(self) -> None:
        """compute_classification_metrics computes exact Hard Surface IoU/FPR/FNR and confusion errors."""
        # Order: grass(0), gravel(1), hard_surface(2), mulch(3)
        cm = np.array([
            [100, 5, 2, 3],   # grass: 2 -> hard_surface
            [4, 50, 7, 10],   # gravel: 10 -> mulch, 7 -> hard_surface
            [1, 6, 40, 2],    # hard_surface: TP=40, FN=9 (6->gravel), FP=2+7+3=12
            [3, 2, 3, 80],    # mulch: 3 -> hard_surface
        ])
        hs, ce = compute_hard_surface_and_error_metrics(cm, CLASS_NAMES)
        self.assertEqual(hs["tp"], 40)
        self.assertEqual(hs["fp"], 12)
        self.assertEqual(hs["fn"], 9)
        self.assertEqual(hs["tn"], int(cm.sum()) - 40 - 12 - 9)
        self.assertAlmostEqual(hs["precision"], 40 / 52)
        self.assertAlmostEqual(hs["recall"], 40 / 49)
        self.assertAlmostEqual(hs["patch_level_iou"], 40 / (40 + 12 + 9))
        self.assertAlmostEqual(hs["fpr"], 12 / (12 + hs["tn"]))
        self.assertAlmostEqual(hs["fnr"], 9 / 49)
        self.assertEqual(ce["gravel_to_mulch"], 10)
        self.assertEqual(ce["hard_surface_to_gravel"], 6)
        self.assertEqual(ce["gravel_to_hard_surface"], 7)
        self.assertEqual(ce["grass_to_hard_surface"], 2)
        self.assertEqual(ce["mulch_to_hard_surface"], 3)
        self.assertEqual(ce["total_false_hard_surface"], 12)

        y_true = [0, 1, 2, 2, 3]
        y_pred = [2, 3, 2, 1, 2]
        metrics = compute_classification_metrics(y_true, y_pred, CLASS_NAMES)
        self.assertEqual(metrics["hard_surface_metrics"]["tp"], 1)
        self.assertEqual(metrics["critical_error_counts"]["grass_to_hard_surface"], 1)
        self.assertEqual(metrics["critical_error_counts"]["mulch_to_hard_surface"], 1)
        self.assertEqual(metrics["critical_error_counts"]["hard_surface_to_gravel"], 1)

    def test_cnn_explainability_and_latency_benchmark(self) -> None:
        """Explainability plots/Grad-CAM and CPU latency benchmark run cleanly on synthetic data."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        norm = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}
        x = torch.randn(1, 3, 64, 64)
        for model in (MultiScaleTerrainCNN(num_classes=4), MSRTerrainCNN(num_classes=4)):
            fig1 = visualize_first_layer_filters(model)
            plt.close(fig1)
            fig2 = visualize_stage_feature_maps(model, x)
            plt.close(fig2)
            fig3, branch_stats = compare_multiscale_branch_activations(model, x)
            plt.close(fig3)
            self.assertEqual(set(branch_stats), {"branch_3x3", "branch_5x5", "branch_7x7"})
            cam, pred_idx, conf = compute_gradcam(model, x)
            self.assertEqual(cam.ndim, 2)
            self.assertGreaterEqual(float(cam.min()), 0.0)
            self.assertLessEqual(float(cam.max()), 1.0 + 1e-6)
            self.assertIn(pred_idx, range(4))
            self.assertGreaterEqual(conf, 0.0)

        lat = benchmark_cnn_latency(
            MultiScaleTerrainCNN(num_classes=4),
            normalization=norm,
            device="cpu",
            batch_sizes=(1, 4),
            warmup=1,
            repeats=2,
        )
        self.assertEqual(len(lat), 2)
        self.assertGreater(lat[0]["forward_only_ms_per_patch_mean"], 0.0)
        self.assertGreater(lat[0]["end_to_end_ms_per_patch_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
