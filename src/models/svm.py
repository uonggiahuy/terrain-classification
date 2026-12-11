"""SVM terrain classifier on the 1,822-dim HSV/LBP/HOG features (owner: Phúc).

One end-to-end pipeline, trained on the full train split::

    raw features -> StandardScaler -> [Nystroem RBF map] -> LinearSVC (one-vs-rest)

* ``kernel="linear"``: no feature map; a linear SVM in the standardized space.
* ``kernel="rbf"``: a Nystroem approximation of the RBF kernel
  ``k(x, x') = exp(-gamma * ||x - x'||^2)`` built from ``n_components`` train
  landmarks, followed by a linear SVM. This keeps fit time linear in the number
  of samples, unlike exact ``SVC`` (O(n^2)-O(n^3)), so both candidates see all
  102k train patches and are compared on equal data.

Every step is fitted inside ``Pipeline.fit``, so scaling statistics and landmarks
come from train only; ``predict`` takes raw 1,822-dim vectors.
"""

from __future__ import annotations

from itertools import product
from typing import Any

from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

KERNELS = ("linear", "rbf")


def build_svm_pipeline(
    kernel: str = "linear",
    C: float = 0.1,
    gamma_factor: float = 1.0,
    n_components: int = 1500,
    n_features: int = 1822,
    class_weight: str | None = "balanced",
    seed: int = 42,
    max_iter: int = 5000,
    probability: bool = False,
) -> Pipeline:
    """Build an unfitted ``scaler -> [nystroem] -> svm`` pipeline.

    Args:
        kernel: ``"linear"`` or ``"rbf"`` (Nystroem-approximated).
        C: Inverse L2 regularisation strength; smaller C = stronger regularisation.
        gamma_factor: RBF width as a multiple of ``1 / n_features`` (sklearn's
            ``gamma="scale"`` on standardized data); ignored for ``linear``.
        n_components: Number of Nystroem landmarks (RBF only).
        n_features: Input dimensionality used to turn ``gamma_factor`` into ``gamma``.
        class_weight: ``"balanced"`` sets ``c_k = N / (K * n_k)``.
        seed: Random state for landmark sampling and the solver.
        max_iter: Iteration cap for liblinear.
        probability: Wrap the SVM in ``CalibratedClassifierCV(cv=3)`` (sigmoid,
            fitted on train folds only) so ``predict_proba`` is available for
            Soft Voting; about 3x fit time.
    """
    if kernel not in KERNELS:
        raise ValueError(f"Unsupported kernel {kernel!r}; use one of {KERNELS}.")
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if kernel == "rbf":
        steps.append(("nystroem", Nystroem(
            kernel="rbf", gamma=gamma_factor / n_features,
            n_components=n_components, random_state=seed,
        )))
    classifier: Any = LinearSVC(
        C=C, class_weight=class_weight, dual=False, max_iter=max_iter, random_state=seed
    )
    if probability:
        from sklearn.calibration import CalibratedClassifierCV

        classifier = CalibratedClassifierCV(classifier, cv=3)
    steps.append(("svm", classifier))
    return Pipeline(steps)


def expand_svm_grid(search: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand ``configs/svm.yaml:search`` into one dict per candidate.

    ``linear`` varies ``C`` only; ``rbf`` varies ``C`` x ``gamma_factor``.
    """
    grid: list[dict[str, Any]] = []
    for kernel in search["kernel"]:
        factors = search.get("gamma_factor", [1.0]) if kernel == "rbf" else [None]
        for factor, C in product(factors, search["C"][kernel]):
            params: dict[str, Any] = {"kernel": kernel, "C": C}
            if factor is not None:
                params["gamma_factor"] = factor
            grid.append(params)
    return grid


def select_config(
    rows: list[dict[str, Any]], metric: str = "val_macro_f1", simplicity_margin: float = 0.01
) -> dict[str, Any]:
    """Pick the final configuration from validation rows.

    The best row by ``metric`` wins, except that the best ``linear`` row is preferred
    when it is within ``simplicity_margin`` of the best ``rbf`` row (simpler model,
    faster inference). The rule is fixed before looking at any test data.
    """
    best = max(rows, key=lambda r: r[metric])
    linear = [r for r in rows if r["kernel"] == "linear"]
    if best["kernel"] != "linear" and linear:
        best_linear = max(linear, key=lambda r: r[metric])
        if best[metric] - best_linear[metric] < simplicity_margin:
            return best_linear
    return best


def decision_scores(pipeline: Pipeline, X: Any) -> Any:
    """Per-class scores aligned with ``pipeline.classes_``: probabilities when
    calibrated, otherwise one-vs-rest margins ``w_k^T z + b_k``."""
    if hasattr(pipeline, "predict_proba"):  # only true when the SVM is calibrated
        return pipeline.predict_proba(X)
    return pipeline.decision_function(X)
