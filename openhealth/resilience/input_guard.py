"""Research helpers for compromised-input detection and selective scoring.

Educational / methods evaluation only — not a hospital cybersecurity product,
IDS, or clinical gate. Synthetic or demo matrices preferred; never PHI.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score


def fit_percentile_bounds(
    X: np.ndarray,
    *,
    lower: float = 0.01,
    upper: float = 0.99,
) -> np.ndarray:
    """
    Per-feature [lo, hi] bounds from training percentiles.

    Returns array of shape (n_features, 2).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError("need 0 <= lower < upper <= 1")
    lo = np.nanpercentile(X, lower * 100.0, axis=0)
    hi = np.nanpercentile(X, upper * 100.0, axis=0)
    return np.column_stack([lo, hi])


def clip_to_bounds(X: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Clip features to fitted bounds; return clipped matrix + clip stats."""
    X = np.asarray(X, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if X.ndim != 2 or bounds.shape != (X.shape[1], 2):
        raise ValueError("bounds must be (n_features, 2) aligned with X")
    lo = bounds[:, 0]
    hi = bounds[:, 1]
    clipped = np.clip(X, lo, hi)
    changed = ~np.isclose(clipped, X, equal_nan=True)
    n_cells = int(changed.sum())
    n_rows = int(np.any(changed, axis=1).sum()) if len(X) else 0
    return clipped, {
        "n_cells_clipped": n_cells,
        "n_rows_touched": n_rows,
        "row_frac_touched": float(n_rows / len(X)) if len(X) else 0.0,
    }


class AnomalyScreener:
    """IsolationForest anomaly scores on imputed tabular rows (research-only)."""

    def __init__(self, *, contamination: float = 0.05, random_state: int = 0):
        if not (0.0 < contamination < 0.5):
            raise ValueError("contamination must be in (0, 0.5)")
        self.contamination = contamination
        self.random_state = random_state
        self._imputer = SimpleImputer(strategy="median")
        self._model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )
        self.threshold_: float | None = None

    def fit(self, X: np.ndarray) -> AnomalyScreener:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be non-empty 2D")
        Xt = self._imputer.fit_transform(X)
        self._model.fit(Xt)
        scores = -self._model.score_samples(Xt)
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("AnomalyScreener.fit() required first")
        Xt = self._imputer.transform(np.asarray(X, dtype=float))
        return -self._model.score_samples(Xt)

    def flag(self, X: np.ndarray) -> np.ndarray:
        return self.scores(X) >= float(self.threshold_)


def abstain_by_anomaly(
    anomaly_scores: np.ndarray,
    *,
    keep_frac: float = 0.8,
) -> np.ndarray:
    """Keep the lowest-anomaly fraction of rows (True = score / keep)."""
    scores = np.asarray(anomaly_scores, dtype=float)
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("anomaly_scores must be non-empty 1D")
    if not (0.0 < keep_frac <= 1.0):
        raise ValueError("keep_frac must be in (0, 1]")
    n = len(scores)
    k = max(1, int(round(keep_frac * n)))
    order = np.argsort(scores)
    keep = np.zeros(n, dtype=bool)
    keep[order[:k]] = True
    return keep


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def evaluate_input_guards(
    model: Any,
    X_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    contamination: float = 0.05,
    keep_frac: float = 0.8,
    clip_lower: float = 0.01,
    clip_upper: float = 0.99,
    random_state: int = 0,
) -> dict[str, Any]:
    """
    Fit clip bounds + anomaly screener on train; evaluate on eval matrix.

    Reports clip touch rate, anomaly flag rate, and metrics under abstention.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_eval = np.asarray(X_eval, dtype=float)
    y_eval = np.asarray(y_eval).astype(int)
    if X_train.shape[1] != X_eval.shape[1]:
        raise ValueError("feature dimension mismatch")
    if len(X_eval) != len(y_eval):
        raise ValueError("X_eval and y_eval length mismatch")

    bounds = fit_percentile_bounds(X_train, lower=clip_lower, upper=clip_upper)
    X_clipped, clip_stats = clip_to_bounds(X_eval, bounds)

    screener = AnomalyScreener(contamination=contamination, random_state=random_state)
    screener.fit(X_train)
    scores = screener.scores(X_eval)
    flags = screener.flag(X_eval)
    keep = abstain_by_anomaly(scores, keep_frac=keep_frac)

    probs_full = model.predict_proba(X_eval)[:, 1]
    probs_keep = probs_full[keep]
    y_keep = y_eval[keep]

    return {
        "disclaimer": (
            "Research input-integrity helpers only — not IDS, SaMD, or "
            "hospital cybersecurity. Synthetic/demo data preferred."
        ),
        "input_clip": {
            "percentile_lower": clip_lower,
            "percentile_upper": clip_upper,
            **clip_stats,
            "n_rows_after_clip_eval": int(len(X_clipped)),
        },
        "anomaly_screen": {
            "method": "IsolationForest",
            "contamination": contamination,
            "threshold": screener.threshold_,
            "flag_rate": float(flags.mean()) if len(flags) else 0.0,
            "n_flagged": int(flags.sum()),
            "n_rows": int(len(flags)),
        },
        "abstention": {
            "keep_frac_target": keep_frac,
            "coverage": float(keep.mean()) if len(keep) else 0.0,
            "n_kept": int(keep.sum()),
            "roc_auc_full": _safe_auc(y_eval, probs_full),
            "brier_full": float(brier_score_loss(y_eval, probs_full)) if len(y_eval) else None,
            "roc_auc_kept": _safe_auc(y_keep, probs_keep) if keep.any() else None,
            "brier_kept": (
                float(brier_score_loss(y_keep, probs_keep)) if keep.any() else None
            ),
        },
    }
