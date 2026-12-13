"""Probability calibration and calibration evaluation for Terrain Ensemble.

Provides:
- CNN Temperature Scaling (`P = softmax(logits / T)`, T > 0, minimizing NLL)
- Frozen-estimator SVM margin calibration (`multinomial_logistic`, `ovr_platt_sigmoid`,
  `temperature_scaling`) without retraining the underlying SVM pipeline
- Optional probability calibration for RF and KNN (`identity`, `temperature_scaling`,
  `ovr_sigmoid`, `ovr_isotonic`), allowing native probabilities to win when helpful
- Calibration metrics: ECE, NLL, Multiclass Brier Score, Reliability Diagram bins,
  Confidence Histogram stats, and binary Hard Surface calibration metrics

Import-safe: no checkpoints or datasets loaded on import.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .model_adapters import CANONICAL_CLASS_NAMES, validate_probabilities


def stable_softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax over `(N, C)` logits or margins."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def compute_nll(
    probs: np.ndarray,
    y_true: Sequence[int],
    num_classes: int = len(CANONICAL_CLASS_NAMES),
    eps: float = 1e-12,
) -> float:
    """Compute mean Negative Log-Likelihood (cross-entropy) in nats."""
    p = validate_probabilities(probs, num_classes=num_classes)
    y = np.asarray(y_true, dtype=np.int64)
    if y.shape[0] != p.shape[0]:
        raise ValueError(f"y_true length {y.shape[0]} != probs length {p.shape[0]}")
    if y.shape[0] == 0:
        return 0.0
    chosen = np.clip(p[np.arange(y.shape[0]), y], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


def compute_multiclass_brier(
    probs: np.ndarray,
    y_true: Sequence[int],
    num_classes: int = len(CANONICAL_CLASS_NAMES),
) -> float:
    """Compute multiclass Brier score: mean_i sum_c (p_ic - y_ic)^2."""
    p = validate_probabilities(probs, num_classes=num_classes)
    y = np.asarray(y_true, dtype=np.int64)
    if y.shape[0] != p.shape[0]:
        raise ValueError(f"y_true length {y.shape[0]} != probs length {p.shape[0]}")
    if y.shape[0] == 0:
        return 0.0
    one_hot = np.zeros_like(p)
    one_hot[np.arange(y.shape[0]), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_ece(
    probs: np.ndarray,
    y_true: Sequence[int],
    n_bins: int = 15,
) -> tuple[float, dict[str, Any]]:
    """Compute top-label Expected Calibration Error (ECE) and reliability bin statistics."""
    p = validate_probabilities(probs, num_classes=probs.shape[1])
    y = np.asarray(y_true, dtype=np.int64)
    if y.shape[0] != p.shape[0]:
        raise ValueError(f"y_true length {y.shape[0]} != probs length {p.shape[0]}")
    if y.shape[0] == 0:
        return 0.0, {"n_bins": int(n_bins), "bins": []}

    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    accuracies = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    mce = 0.0
    bins_info: list[dict[str, Any]] = []
    n_total = float(len(y))

    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_total) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
            gap = 0.0
        bins_info.append({
            "bin_index": i,
            "lower": round(lo, 6),
            "upper": round(hi, 6),
            "count": count,
            "fraction": float(count / n_total),
            "avg_confidence": avg_conf,
            "avg_accuracy": avg_acc,
            "gap": gap,
        })

    return float(ece), {
        "n_bins": int(n_bins),
        "ece": float(ece),
        "mce": float(mce),
        "mean_confidence": float(np.mean(confidences)),
        "mean_accuracy": float(np.mean(accuracies)),
        "bins": bins_info,
    }


def compute_binary_calibration(
    pos_probs: np.ndarray,
    y_binary: Sequence[int],
    n_bins: int = 15,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute binary ECE, NLL, Brier score, and reliability bins for one target class."""
    p = np.clip(np.asarray(pos_probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_binary, dtype=np.int64)
    if p.shape[0] != y.shape[0]:
        raise ValueError("pos_probs and y_binary length mismatch")
    if p.shape[0] == 0:
        return {"ece": 0.0, "nll": 0.0, "brier": 0.0, "positive_rate": 0.0, "bins": []}

    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins_info: list[dict[str, Any]] = []
    n_total = float(len(y))
    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi) if i == 0 else (p > lo) & (p <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_p = float(np.mean(p[mask]))
            emp_freq = float(np.mean(y[mask]))
            gap = abs(emp_freq - avg_p)
            ece += (count / n_total) * gap
        else:
            avg_p = 0.0
            emp_freq = 0.0
            gap = 0.0
        bins_info.append({
            "bin_index": i,
            "lower": round(lo, 6),
            "upper": round(hi, 6),
            "count": count,
            "avg_prob": avg_p,
            "empirical_positive_rate": emp_freq,
            "gap": gap,
        })

    return {
        "ece": float(ece),
        "nll": nll,
        "brier": brier,
        "positive_rate": float(np.mean(y)),
        "mean_predicted_prob": float(np.mean(p)),
        "bins": bins_info,
    }


def evaluate_calibration(
    probs: np.ndarray,
    y_true: Sequence[int],
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    n_bins: int = 15,
    hard_surface_class: str = "hard_surface",
) -> dict[str, Any]:
    """Evaluate top-label ECE, NLL, Multiclass Brier, and Hard Surface calibration."""
    y = np.asarray(y_true, dtype=np.int64)
    num_classes = len(class_names)
    p = validate_probabilities(probs, num_classes=num_classes)
    ece, reliability = compute_ece(p, y, n_bins=n_bins)
    nll = compute_nll(p, y, num_classes=num_classes)
    brier = compute_multiclass_brier(p, y, num_classes=num_classes)

    hs_cal = None
    if hard_surface_class in class_names:
        hs_idx = list(class_names).index(hard_surface_class)
        y_hs = (y == hs_idx).astype(np.int64)
        hs_cal = compute_binary_calibration(p[:, hs_idx], y_hs, n_bins=n_bins)

    return {
        "n_samples": int(len(y)),
        "ece": float(ece),
        "nll": float(nll),
        "brier": float(brier),
        "accuracy": float(np.mean(np.argmax(p, axis=1) == y)) if len(y) > 0 else 0.0,
        "reliability_diagram": reliability,
        "hard_surface_calibration": hs_cal,
    }


class TemperatureScaler:
    """Scalar Temperature Scaling (`softmax(logits / T)`, T > 0) for frozen CNN logits."""

    def __init__(self, temperature: float = 1.0) -> None:
        if float(temperature) <= 0.0:
            raise ValueError(f"Temperature must be positive, got {temperature!r}")
        self.temperature: float = float(temperature)
        self.fit_info: dict[str, Any] = {}

    def fit(self, logits: np.ndarray, y_true: Sequence[int]) -> TemperatureScaler:
        """Fit T > 0 minimizing NLL on calibration logits without updating model weights."""
        arr = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[0] != y.shape[0] or arr.shape[0] == 0:
            raise ValueError("Non-empty matching (N, C) logits and (N,) labels required.")

        def _objective(log_t: np.ndarray) -> float:
            temp = float(np.exp(log_t[0]))
            scaled = arr / temp
            scaled = scaled - np.max(scaled, axis=1, keepdims=True)
            log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
            return float(-np.mean(log_probs[np.arange(y.shape[0]), y]))

        nll_before = _objective(np.array([0.0]))
        res = minimize(
            _objective,
            x0=np.array([np.log(max(self.temperature, 1e-3))], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(float(np.log(0.05)), float(np.log(20.0)))],
        )
        self.temperature = float(np.exp(res.x[0]))
        self.fit_info = {
            "n_samples": int(arr.shape[0]),
            "nll_before": float(nll_before),
            "nll_after": float(res.fun),
            "success": bool(res.success),
            "nit": int(getattr(res, "nit", 0)),
        }
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Apply `softmax(logits / T)` returning validated `(N, C)` probabilities."""
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        probs = stable_softmax(arr / self.temperature)
        return validate_probabilities(probs, num_classes=arr.shape[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "temperature_scaling",
            "temperature": float(self.temperature),
            "fit_info": dict(self.fit_info),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TemperatureScaler:
        obj = cls(temperature=float(data["temperature"]))
        obj.fit_info = dict(data.get("fit_info", {}))
        return obj

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> TemperatureScaler:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class SVMMarginCalibrator:
    """Frozen-estimator probability calibrator operating on SVM decision_function margins."""

    SUPPORTED_METHODS = ("multinomial_logistic", "ovr_platt_sigmoid", "temperature_scaling")

    def __init__(self, method: str = "multinomial_logistic", seed: int = 42) -> None:
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported SVM calibration method {method!r}; expected one of {self.SUPPORTED_METHODS}."
            )
        self.method = method
        self.seed = int(seed)
        self.num_classes: int = 4
        self._estimator: Any = None
        self._binary_calibrators: list[Any] = []
        self._temp_scaler: TemperatureScaler | None = None
        self.fit_info: dict[str, Any] = {}

    def fit(self, margins: np.ndarray, y_true: Sequence[int]) -> SVMMarginCalibrator:
        """Fit calibration mapping from frozen SVM OvR margins `(N, C)` to calibrated probs."""
        X = np.asarray(margins, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("Non-empty matching margins and y_true required.")
        self.num_classes = int(X.shape[1])

        if self.method == "multinomial_logistic":
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
            clf.fit(X, y)
            self._estimator = clf
        elif self.method == "ovr_platt_sigmoid":
            self._binary_calibrators = []
            for c in range(self.num_classes):
                y_bin = (y == c).astype(np.int64)
                if np.unique(y_bin).size < 2:
                    self._binary_calibrators.append(None)
                else:
                    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
                    lr.fit(X[:, c : c + 1], y_bin)
                    self._binary_calibrators.append(lr)
        elif self.method == "temperature_scaling":
            ts = TemperatureScaler(temperature=1.0)
            ts.fit(X, y)
            self._temp_scaler = ts

        self.fit_info = {"method": self.method, "n_samples": int(X.shape[0])}
        return self

    def predict_proba(self, margins: np.ndarray) -> np.ndarray:
        """Map `(N, C)` SVM margins to validated calibrated `(N, C)` probabilities."""
        X = np.asarray(margins, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.empty((0, self.num_classes), dtype=np.float64)

        if self.method == "multinomial_logistic":
            raw = self._estimator.predict_proba(X)
            classes = [int(c) for c in self._estimator.classes_]
            if len(classes) == self.num_classes and classes == list(range(self.num_classes)):
                probs = raw
            else:
                probs = np.full((X.shape[0], self.num_classes), 1e-12, dtype=np.float64)
                for col_idx, cls_id in enumerate(classes):
                    probs[:, cls_id] = raw[:, col_idx]
        elif self.method == "ovr_platt_sigmoid":
            probs = np.empty((X.shape[0], self.num_classes), dtype=np.float64)
            for c in range(self.num_classes):
                cal = self._binary_calibrators[c]
                if cal is None:
                    probs[:, c] = 1e-6
                else:
                    probs[:, c] = cal.predict_proba(X[:, c : c + 1])[:, 1]
            row_sums = probs.sum(axis=1, keepdims=True)
            probs = np.where(row_sums > 0.0, probs / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / self.num_classes)
        elif self.method == "temperature_scaling":
            assert self._temp_scaler is not None
            probs = self._temp_scaler.predict_proba(X)
        else:
            raise RuntimeError(f"Unknown SVM calibration method {self.method!r}")

        return validate_probabilities(probs, num_classes=self.num_classes)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> SVMMarginCalibrator:
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SVMMarginCalibrator, got {type(obj)!r}")
        return obj


class ProbabilityCalibrator:
    """Post-hoc probability calibrator for RF/KNN (`identity`, `temperature_scaling`, `ovr_sigmoid`, `ovr_isotonic`)."""

    SUPPORTED_METHODS = ("identity", "temperature_scaling", "ovr_sigmoid", "ovr_isotonic")

    def __init__(self, method: str = "identity", seed: int = 42, eps: float = 1e-6) -> None:
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported ProbabilityCalibrator method {method!r}; expected one of {self.SUPPORTED_METHODS}."
            )
        self.method = method
        self.seed = int(seed)
        self.eps = float(eps)
        self.num_classes: int = 4
        self._temp_scaler: TemperatureScaler | None = None
        self._per_class_calibrators: list[Any] = []
        self.fit_info: dict[str, Any] = {}

    def _to_log_odds(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p))

    def fit(self, probs: np.ndarray, y_true: Sequence[int]) -> ProbabilityCalibrator:
        """Fit calibrator on existing `(N, C)` model probabilities."""
        p = validate_probabilities(probs, num_classes=probs.shape[1])
        y = np.asarray(y_true, dtype=np.int64)
        self.num_classes = int(p.shape[1])

        if self.method == "identity":
            pass
        elif self.method == "temperature_scaling":
            log_p = np.log(np.clip(p, 1e-12, 1.0))
            ts = TemperatureScaler(temperature=1.0)
            ts.fit(log_p, y)
            self._temp_scaler = ts
        elif self.method == "ovr_sigmoid":
            logits = self._to_log_odds(p)
            self._per_class_calibrators = []
            for c in range(self.num_classes):
                y_bin = (y == c).astype(np.int64)
                if np.unique(y_bin).size < 2:
                    self._per_class_calibrators.append(None)
                else:
                    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
                    lr.fit(logits[:, c : c + 1], y_bin)
                    self._per_class_calibrators.append(lr)
        elif self.method == "ovr_isotonic":
            self._per_class_calibrators = []
            for c in range(self.num_classes):
                y_bin = (y == c).astype(np.float64)
                if np.unique(y_bin).size < 2:
                    self._per_class_calibrators.append(None)
                else:
                    iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
                    iso.fit(p[:, c], y_bin)
                    self._per_class_calibrators.append(iso)

        self.fit_info = {"method": self.method, "n_samples": int(p.shape[0])}
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        """Transform `(N, C)` model probabilities into calibrated `(N, C)` probabilities."""
        p = validate_probabilities(probs, num_classes=self.num_classes)
        if p.shape[0] == 0 or self.method == "identity":
            return p

        if self.method == "temperature_scaling":
            assert self._temp_scaler is not None
            return self._temp_scaler.predict_proba(np.log(np.clip(p, 1e-12, 1.0)))

        out = np.empty_like(p, dtype=np.float64)
        if self.method == "ovr_sigmoid":
            logits = self._to_log_odds(p)
            for c in range(self.num_classes):
                cal = self._per_class_calibrators[c]
                out[:, c] = p[:, c] if cal is None else cal.predict_proba(logits[:, c : c + 1])[:, 1]
        elif self.method == "ovr_isotonic":
            for c in range(self.num_classes):
                cal = self._per_class_calibrators[c]
                out[:, c] = p[:, c] if cal is None else cal.predict(p[:, c])
        row_sums = out.sum(axis=1, keepdims=True)
        out = np.where(row_sums > 0.0, out / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / self.num_classes)
        return validate_probabilities(out, num_classes=self.num_classes)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> ProbabilityCalibrator:
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ProbabilityCalibrator, got {type(obj)!r}")
        return obj


def fit_and_select_svm_calibrator(
    margins_cal: np.ndarray,
    y_cal: Sequence[int],
    margins_eval: np.ndarray | None = None,
    y_eval: Sequence[int] | None = None,
    candidates: Sequence[str] = SVMMarginCalibrator.SUPPORTED_METHODS,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    seed: int = 42,
) -> tuple[SVMMarginCalibrator, dict[str, Any]]:
    """Fit candidate frozen-margin calibrators on cal subset and select lowest-NLL calibrator."""
    eval_m = margins_cal if margins_eval is None else margins_eval
    eval_y = y_cal if y_eval is None else y_eval

    uncal_probs = stable_softmax(eval_m)
    report: dict[str, Any] = {
        "before_uncalibrated_softmax": evaluate_calibration(uncal_probs, eval_y, class_names=class_names),
        "candidates": {},
    }

    best_method = None
    best_calibrator: SVMMarginCalibrator | None = None
    best_nll = float("inf")

    for method in candidates:
        cal = SVMMarginCalibrator(method=method, seed=seed).fit(margins_cal, y_cal)
        eval_probs = cal.predict_proba(eval_m)
        metrics = evaluate_calibration(eval_probs, eval_y, class_names=class_names)
        report["candidates"][method] = metrics
        if metrics["nll"] < best_nll:
            best_nll = metrics["nll"]
            best_method = method
            best_calibrator = cal

    assert best_calibrator is not None
    report["selected_method"] = best_method
    report["after"] = report["candidates"][best_method]
    return best_calibrator, report


def fit_and_select_probability_calibrator(
    probs_cal: np.ndarray,
    y_cal: Sequence[int],
    probs_eval: np.ndarray | None = None,
    y_eval: Sequence[int] | None = None,
    candidates: Sequence[str] = ProbabilityCalibrator.SUPPORTED_METHODS,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    seed: int = 42,
) -> tuple[ProbabilityCalibrator, dict[str, Any]]:
    """Evaluate native vs calibrated probabilities and select lowest-NLL (allows 'identity')."""
    eval_p = probs_cal if probs_eval is None else probs_eval
    eval_y = y_cal if y_eval is None else y_eval

    report: dict[str, Any] = {
        "before_native": evaluate_calibration(eval_p, eval_y, class_names=class_names),
        "candidates": {},
    }

    best_method = None
    best_calibrator: ProbabilityCalibrator | None = None
    best_nll = float("inf")

    for method in candidates:
        cal = ProbabilityCalibrator(method=method, seed=seed).fit(probs_cal, y_cal)
        cal_probs = cal.predict_proba(eval_p)
        metrics = evaluate_calibration(cal_probs, eval_y, class_names=class_names)
        report["candidates"][method] = metrics
        if metrics["nll"] < best_nll:
            best_nll = metrics["nll"]
            best_method = method
            best_calibrator = cal

    assert best_calibrator is not None
    report["selected_method"] = best_method
    report["after"] = report["candidates"][best_method]
    return best_calibrator, report


def fit_ensemble_calibrators(
    cache_cal: Mapping[str, Any],
    cache_eval: Mapping[str, Any] | None = None,
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    seed: int = 42,
    cache_select: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit CNN TemperatureScaler, SVM MarginCalibrator, RF & KNN ProbabilityCalibrators.

    When `cache_select` is provided (recommended: tuning subset), candidate calibration
    methods for SVM/RF/KNN are selected by lowest NLL on `cache_select` (outside the fit
    set `cache_cal` and without peeking at `cache_eval`), and full before/after metrics
    are reported on `cache_eval` (or `cache_select` if `cache_eval` is None).
    """
    sel = cache_select if cache_select is not None else (cache_eval if cache_eval is not None else cache_cal)
    ev = cache_eval if cache_eval is not None else sel

    y_cal = np.asarray(cache_cal["y_true"], dtype=np.int64)
    y_sel = np.asarray(sel["y_true"], dtype=np.int64)
    y_ev = np.asarray(ev["y_true"], dtype=np.int64)

    cnn_ts = TemperatureScaler(temperature=1.0).fit(cache_cal["cnn_logits"], y_cal)
    cnn_sel_before = evaluate_calibration(stable_softmax(sel["cnn_logits"]), y_sel, class_names=class_names)
    cnn_sel_after = evaluate_calibration(cnn_ts.predict_proba(sel["cnn_logits"]), y_sel, class_names=class_names)
    cnn_ev_before = evaluate_calibration(stable_softmax(ev["cnn_logits"]), y_ev, class_names=class_names)
    cnn_ev_after = evaluate_calibration(cnn_ts.predict_proba(ev["cnn_logits"]), y_ev, class_names=class_names)

    svm_cal, svm_report = fit_and_select_svm_calibrator(
        cache_cal["svm_margins"], y_cal, sel["svm_margins"], y_sel, class_names=class_names, seed=seed
    )
    rf_cal, rf_report = fit_and_select_probability_calibrator(
        cache_cal["rf_probs"], y_cal, sel["rf_probs"], y_sel, class_names=class_names, seed=seed
    )
    knn_cal, knn_report = fit_and_select_probability_calibrator(
        cache_cal["knn_probs"], y_cal, sel["knn_probs"], y_sel, class_names=class_names, seed=seed
    )

    if cache_eval is not None and cache_select is not None:
        svm_report["selection_split_summary"] = {
            "before": svm_report["before_uncalibrated_softmax"],
            "after": svm_report["after"],
        }
        svm_report["before_uncalibrated_softmax"] = evaluate_calibration(
            stable_softmax(ev["svm_margins"]), y_ev, class_names=class_names
        )
        svm_report["after"] = evaluate_calibration(
            svm_cal.predict_proba(ev["svm_margins"]), y_ev, class_names=class_names
        )

        rf_report["selection_split_summary"] = {"before": rf_report["before_native"], "after": rf_report["after"]}
        rf_report["before_native"] = evaluate_calibration(ev["rf_probs"], y_ev, class_names=class_names)
        rf_report["after"] = evaluate_calibration(rf_cal.predict_proba(ev["rf_probs"]), y_ev, class_names=class_names)

        knn_report["selection_split_summary"] = {"before": knn_report["before_native"], "after": knn_report["after"]}
        knn_report["before_native"] = evaluate_calibration(ev["knn_probs"], y_ev, class_names=class_names)
        knn_report["after"] = evaluate_calibration(knn_cal.predict_proba(ev["knn_probs"]), y_ev, class_names=class_names)

    calibrators = {"cnn": cnn_ts, "svm": svm_cal, "rf": rf_cal, "knn": knn_cal}
    summary = {
        "fit_samples": int(len(y_cal)),
        "selection_samples": int(len(y_sel)),
        "eval_samples": int(len(y_ev)),
        "selection_split_distinct_from_eval": bool(cache_select is not None and cache_eval is not None),
        "cnn": {
            "selected_method": "temperature_scaling",
            "temperature": float(cnn_ts.temperature),
            "selection_split_summary": {"before": cnn_sel_before, "after": cnn_sel_after},
            "before": cnn_ev_before,
            "after": cnn_ev_after,
        },
        "svm": svm_report,
        "rf": rf_report,
        "knn": knn_report,
    }
    return calibrators, summary


def run_loso_calibration_diagnostic(
    cache: Mapping[str, Any],
    splits: Mapping[str, Any],
    class_names: Sequence[str] = CANONICAL_CLASS_NAMES,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Leave-One-Sequence-Out (3-fold) calibration diagnostic, logging missing classes explicitly."""
    folds_out: list[dict[str, Any]] = []
    for fold in splits.get("loso_folds", []):
        held_seq = str(fold["held_out_sequence"])
        tr_idx = np.asarray(fold["train_indices"], dtype=np.int64)
        ev_idx = np.asarray(fold["eval_indices"], dtype=np.int64)
        sub_tr = {k: np.asarray(v)[tr_idx] for k, v in cache.items()}
        sub_ev = {k: np.asarray(v)[ev_idx] for k, v in cache.items()}
        cals, rep = fit_ensemble_calibrators(sub_tr, cache_eval=sub_ev, class_names=class_names, seed=seed)
        missing_classes = [c for c, cnt in fold["eval_class_counts"].items() if int(cnt) == 0]
        folds_out.append({
            "held_out_sequence": held_seq,
            "n_train_sequences_samples": int(len(tr_idx)),
            "n_held_out_samples": int(len(ev_idx)),
            "held_out_class_counts": fold["eval_class_counts"],
            "missing_classes_in_held_out": missing_classes,
            "cnn_temperature": float(cals["cnn"].temperature),
            "selected_methods": {m: rep[m]["selected_method"] for m in ("cnn", "svm", "rf", "knn")},
            "nll_before": {
                "cnn": rep["cnn"]["before"]["nll"],
                "svm": rep["svm"]["before_uncalibrated_softmax"]["nll"],
                "rf": rep["rf"]["before_native"]["nll"],
                "knn": rep["knn"]["before_native"]["nll"],
            },
            "nll_after": {m: rep[m]["after"]["nll"] for m in ("cnn", "svm", "rf", "knn")},
            "ece_before": {
                "cnn": rep["cnn"]["before"]["ece"],
                "svm": rep["svm"]["before_uncalibrated_softmax"]["ece"],
                "rf": rep["rf"]["before_native"]["ece"],
                "knn": rep["knn"]["before_native"]["ece"],
            },
            "ece_after": {m: rep[m]["after"]["ece"] for m in ("cnn", "svm", "rf", "knn")},
        })
    return {
        "note": (
            "LOSO folds are reported solely as sequence-shift robustness diagnostics; each held-out sequence "
            "lacks at least one terrain class or has only 1 sample of hard_surface (trail-4)."
        ),
        "folds": folds_out,
    }


def save_calibration_bundle(
    calibrators: Mapping[str, Any],
    summary: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    """Save fitted calibrators + summary into `calibration/` and return relative filenames."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    if calibrators.get("cnn") is not None:
        p = calibrators["cnn"].save(out_dir / "cnn_temperature.json")
        saved["cnn"] = p.name
    if calibrators.get("svm") is not None:
        p = calibrators["svm"].save(out_dir / "svm_calibrator.joblib")
        saved["svm"] = p.name
    if calibrators.get("rf") is not None:
        p = calibrators["rf"].save(out_dir / "rf_calibrator.joblib")
        saved["rf"] = p.name
    if calibrators.get("knn") is not None:
        p = calibrators["knn"].save(out_dir / "knn_calibrator.joblib")
        saved["knn"] = p.name

    summary_path = out_dir / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    saved["summary"] = summary_path.name
    return saved


def load_calibration_bundle(calibration_dir: str | Path) -> dict[str, Any]:
    """Load saved calibrators from a `calibration/` directory."""
    cdir = Path(calibration_dir)
    loaded: dict[str, Any] = {}
    if (cdir / "cnn_temperature.json").is_file():
        loaded["cnn"] = TemperatureScaler.load(cdir / "cnn_temperature.json")
    if (cdir / "svm_calibrator.joblib").is_file():
        loaded["svm"] = SVMMarginCalibrator.load(cdir / "svm_calibrator.joblib")
    if (cdir / "rf_calibrator.joblib").is_file():
        loaded["rf"] = ProbabilityCalibrator.load(cdir / "rf_calibrator.joblib")
    if (cdir / "knn_calibrator.joblib").is_file():
        loaded["knn"] = ProbabilityCalibrator.load(cdir / "knn_calibrator.joblib")
    return loaded
