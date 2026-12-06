"""XAI / SHAP integrity auditor: pre/post-perturbation rank stability.

Tracks Spearman correlation of mean |SHAP| and Rank-Biased Overlap (k=5).
Research / education only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr


def rank_biased_overlap(
    ranking_a: list[str],
    ranking_b: list[str],
    *,
    k: int = 5,
    p: float = 0.9,
) -> float:
    """
    Rank-Biased Overlap (Webber et al.) truncated to top-k.

    Returns a score in [0, 1]; 1 = identical top-k orderings.
    """
    a = list(ranking_a)[:k]
    b = list(ranking_b)[:k]
    if not a or not b:
        return 0.0
    depth = min(len(a), len(b), k)
    score = 0.0
    weight_sum = 0.0
    for d in range(1, depth + 1):
        inter = len(set(a[:d]) & set(b[:d])) / float(d)
        w = (1.0 - p) * (p ** (d - 1))
        score += w * inter
        weight_sum += w
    return float(score / weight_sum) if weight_sum else 0.0


def mean_abs_shap_ranking(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
    *,
    max_rows: int = 64,
    random_state: int = 0,
) -> tuple[list[str], np.ndarray]:
    """Return feature names sorted by mean |SHAP| (desc) and the mean |SHAP| vector."""
    import shap

    X = np.asarray(X, dtype=float)
    if len(X) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X = X[idx]
    # Prefer Linear/Tree explainer; fall back to general Explainer.
    try:
        explainer = shap.Explainer(model.predict_proba, X)
        sv = explainer(X)
        values = np.asarray(sv.values)
        if values.ndim == 3:
            # (n, features, classes) → positive class
            values = values[:, :, 1] if values.shape[-1] > 1 else values[:, :, 0]
    except Exception:
        # Coefficient magnitude fallback for linear models without SHAP path
        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_).reshape(-1)
            order = np.argsort(-np.abs(coef))
            names = [feature_names[i] for i in order]
            return names, np.abs(coef)
        raise
    mean_abs = np.mean(np.abs(values), axis=0)
    order = np.argsort(-mean_abs)
    names = [feature_names[i] for i in order]
    return names, mean_abs


def shap_stability_audit(
    model: Any,
    X_clean: np.ndarray,
    X_perturbed: np.ndarray,
    feature_names: list[str],
    *,
    k: int = 5,
    max_rows: int = 64,
    random_state: int = 0,
) -> dict[str, Any]:
    """Compare SHAP rankings before/after perturbation via Spearman + RBO@k."""
    if len(feature_names) != X_clean.shape[1]:
        raise ValueError("feature_names must match n_features")
    rank_c, mag_c = mean_abs_shap_ranking(
        model, X_clean, feature_names, max_rows=max_rows, random_state=random_state
    )
    rank_p, mag_p = mean_abs_shap_ranking(
        model, X_perturbed, feature_names, max_rows=max_rows, random_state=random_state
    )
    # Spearman on magnitude vectors aligned by feature index
    rho, pval = spearmanr(mag_c, mag_p)
    rbo = rank_biased_overlap(rank_c, rank_p, k=k)
    return {
        "k": k,
        "spearman_rho": float(rho) if rho == rho else None,  # NaN check
        "spearman_pvalue": float(pval) if pval == pval else None,
        "rbo": float(rbo),
        "top_k_clean": rank_c[:k],
        "top_k_perturbed": rank_p[:k],
        "disclaimer": (
            "SHAP stability on research matrices only — not a certification of "
            "explanation faithfulness in clinical deployment."
        ),
    }
