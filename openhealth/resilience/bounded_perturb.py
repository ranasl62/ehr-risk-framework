"""Bounded L∞ feature-manipulation stress tests (research / educational).

Simulates compromised tabular inputs in z-score units. Not adversarial
red-teaming of a live EHR and not a penetration-test toolkit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))


def bounded_linf_feature_attack(
    X: np.ndarray,
    *,
    epsilon: float = 0.5,
    train_mean: np.ndarray | None = None,
    train_std: np.ndarray | None = None,
    random_state: int = 0,
) -> np.ndarray:
    """
    Add per-feature shifts of ±epsilon · σ (training scale), sign chosen randomly.

    When train_mean/std omitted, uses column stats of X itself (demo-only).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    rng = np.random.default_rng(random_state)
    if train_mean is None:
        train_mean = np.nanmean(X, axis=0)
    if train_std is None:
        train_std = np.nanstd(X, axis=0)
    train_mean = np.asarray(train_mean, dtype=float)
    train_std = np.asarray(train_std, dtype=float)
    if train_mean.shape != (X.shape[1],) or train_std.shape != (X.shape[1],):
        raise ValueError("train_mean/std must match n_features")
    sd = np.where(train_std > 0, train_std, 1.0)
    signs = rng.choice([-1.0, 1.0], size=X.shape)
    return X + signs * float(epsilon) * sd


def bounded_linf_stress_test(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    epsilon: float = 0.5,
    train_mean: np.ndarray | None = None,
    train_std: np.ndarray | None = None,
    random_state: int = 0,
) -> dict[str, Any]:
    """Compare clean vs L∞-perturbed ROC-AUC / Brier on the same labels."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be 2D and aligned with y")

    base_prob = model.predict_proba(X)[:, 1]
    base_auc = _safe_auc(y, base_prob)
    base_brier = float(brier_score_loss(y, base_prob))

    X_atk = bounded_linf_feature_attack(
        X,
        epsilon=epsilon,
        train_mean=train_mean,
        train_std=train_std,
        random_state=random_state,
    )
    atk_prob = model.predict_proba(X_atk)[:, 1]
    atk_auc = _safe_auc(y, atk_prob)
    atk_brier = float(brier_score_loss(y, atk_prob))

    return {
        "epsilon_z": float(epsilon),
        "baseline": {"roc_auc": base_auc, "brier": base_brier},
        "perturbed": {"roc_auc": atk_auc, "brier": atk_brier},
        "delta_roc_auc": (
            None if base_auc is None or atk_auc is None else float(atk_auc - base_auc)
        ),
        "delta_brier": float(atk_brier - base_brier),
        "n_rows": int(len(y)),
        "disclaimer": (
            "Simulated z-score L∞ feature shifts only — not clinical-unit "
            "budgets and not a live EHR attack."
        ),
    }
