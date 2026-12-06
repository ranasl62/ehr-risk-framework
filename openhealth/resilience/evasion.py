"""Adversarial evasion stress-tester: ℓ∞ feature-bounded perturbation sweeps.

Research / education only. Supports logistic regression, random forest, XGBoost
via a shared predict_proba interface. Not a penetration-test toolkit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def _predict_proba(model: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def linf_perturb(
    X: np.ndarray,
    *,
    epsilon: float,
    train_std: np.ndarray | None = None,
    random_state: int = 0,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    rng = np.random.default_rng(random_state)
    if train_std is None:
        train_std = np.nanstd(X, axis=0)
    sd = np.asarray(train_std, dtype=float)
    sd = np.where(sd > 0, sd, 1.0)
    signs = rng.choice([-1.0, 1.0], size=X.shape)
    return X + signs * float(epsilon) * sd


def clinical_flip_rate(
    p_clean: np.ndarray,
    p_atk: np.ndarray,
    *,
    threshold: float = 0.5,
) -> float:
    """Fraction of rows whose hard class flips under attack."""
    c = (np.asarray(p_clean) >= threshold).astype(int)
    a = (np.asarray(p_atk) >= threshold).astype(int)
    if len(c) == 0:
        return 0.0
    return float(np.mean(c != a))


def evasion_stress_sweep(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    epsilons: list[float] | tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    train_std: np.ndarray | None = None,
    threshold: float = 0.5,
    random_state: int = 0,
) -> dict[str, Any]:
    """Sweep ℓ∞ budgets and log AUC / Brier / clinical flip-rate."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be 2D and aligned with y")
    if train_std is None:
        train_std = np.nanstd(X, axis=0)

    p0 = _predict_proba(model, X)
    base = {
        "roc_auc": _safe_auc(y, p0),
        "brier": float(brier_score_loss(y, p0)),
    }
    curve: list[dict[str, Any]] = []
    for eps in epsilons:
        Xp = linf_perturb(X, epsilon=float(eps), train_std=train_std, random_state=random_state)
        p = _predict_proba(model, Xp)
        auc = _safe_auc(y, p)
        curve.append(
            {
                "epsilon": float(eps),
                "roc_auc": auc,
                "brier": float(brier_score_loss(y, p)),
                "delta_roc_auc": None if base["roc_auc"] is None or auc is None else float(auc - base["roc_auc"]),
                "clinical_flip_rate": clinical_flip_rate(p0, p, threshold=threshold),
            }
        )
    return {
        "baseline": base,
        "curve": curve,
        "n_rows": int(len(y)),
        "threshold": threshold,
        "disclaimer": (
            "Simulated ℓ∞ evasion stress only — not a live EHR attack and not "
            "hospital cybersecurity certification."
        ),
    }
