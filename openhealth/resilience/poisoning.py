"""Data poisoning simulator: controlled label-flip and feature corruption.

Rates 1%, 5%, 10% with degradation metrics. Research / education only.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def label_flip(
    y: np.ndarray,
    rate: float,
    *,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 <= rate <= 1.0):
        raise ValueError("rate must be in [0, 1]")
    rng = np.random.default_rng(random_state)
    y = np.asarray(y).astype(int).copy()
    n = len(y)
    k = int(round(rate * n))
    mask = np.zeros(n, dtype=bool)
    if k:
        idx = rng.choice(n, size=k, replace=False)
        mask[idx] = True
        y[mask] = 1 - y[mask]
    return y, mask


def feature_corrupt(
    X: np.ndarray,
    rate: float,
    *,
    noise_scale: float = 1.0,
    random_state: int = 0,
) -> np.ndarray:
    if not (0.0 <= rate <= 1.0):
        raise ValueError("rate must be in [0, 1]")
    rng = np.random.default_rng(random_state)
    out = np.asarray(X, dtype=float).copy()
    n = len(out)
    k = int(round(rate * n))
    if k == 0:
        return out
    idx = rng.choice(n, size=k, replace=False)
    sd = np.nanstd(out, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    noise = rng.normal(0.0, noise_scale, size=(k, out.shape[1]))
    out[idx] = out[idx] + noise * sd
    return out


def _refit_and_score(
    fit_fn: Callable[[np.ndarray, np.ndarray], Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    model = fit_fn(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": _safe_auc(y_test, p),
        "brier": float(brier_score_loss(y_test, p)),
    }


def poisoning_sensitivity(
    fit_fn: Callable[[np.ndarray, np.ndarray], Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    rates: list[float] | tuple[float, ...] = (0.01, 0.05, 0.10),
    random_state: int = 0,
) -> dict[str, Any]:
    """
    Retrain after label-flip and feature-corruption at each rate; report deltas.

    ``fit_fn(X, y) -> model`` must return an estimator with ``predict_proba``.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).astype(int)
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test).astype(int)

    clean = _refit_and_score(fit_fn, X_train, y_train, X_test, y_test)
    label_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    for i, rate in enumerate(rates):
        y_p, _ = label_flip(y_train, float(rate), random_state=random_state + i)
        m_lab = _refit_and_score(fit_fn, X_train, y_p, X_test, y_test)
        label_rows.append(
            {
                "rate": float(rate),
                **m_lab,
                "delta_roc_auc": (
                    None
                    if clean["roc_auc"] is None or m_lab["roc_auc"] is None
                    else float(m_lab["roc_auc"] - clean["roc_auc"])
                ),
            }
        )
        X_p = feature_corrupt(X_train, float(rate), random_state=random_state + 100 + i)
        m_feat = _refit_and_score(fit_fn, X_p, y_train, X_test, y_test)
        feature_rows.append(
            {
                "rate": float(rate),
                **m_feat,
                "delta_roc_auc": (
                    None
                    if clean["roc_auc"] is None or m_feat["roc_auc"] is None
                    else float(m_feat["roc_auc"] - clean["roc_auc"])
                ),
            }
        )
    return {
        "clean": clean,
        "label_flip": label_rows,
        "feature_corrupt": feature_rows,
        "disclaimer": (
            "Simulated poisoning on research splits only — not evidence of a "
            "real EHR supply-chain attack."
        ),
    }
