"""Multi-hospital non-IID federated simulation sandbox (research / education).

Local training per site with optional ε-DP noise on reported metrics and a
centralized comparative report. Not a production FL platform and not HIPAA DP.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def _site_shift(X: np.ndarray, site: int, rng: np.random.Generator) -> np.ndarray:
    """Induce non-IID covariate shift per site."""
    out = X.copy()
    out += float(site) * 0.15 + rng.normal(0.0, 0.05, size=out.shape)
    return out


def _dp_noise(value: float, epsilon: float | None, rng: np.random.Generator) -> float:
    if epsilon is None or epsilon <= 0:
        return float(value)
    # Laplace mechanism toy noise (sensitivity≈1 for metrics in [0,1])
    scale = 1.0 / float(epsilon)
    return float(value + rng.laplace(0.0, scale))


def run_federated_sim(
    *,
    n_sites: int = 3,
    n_samples: int = 600,
    epsilon_dp: float | None = None,
    seed: int = 0,
    out_dir: Path | str | None = None,
) -> Path:
    if n_sites < 2:
        raise ValueError("n_sites must be >= 2")
    if n_samples < 50:
        raise ValueError("n_samples must be >= 50")
    rng = np.random.default_rng(seed)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=seed,
    )
    site_ids = rng.integers(0, n_sites, size=len(X))
    site_rows: list[dict[str, Any]] = []
    for s in range(n_sites):
        mask = site_ids == s
        Xs = _site_shift(X[mask], s, rng)
        ys = y[mask]
        if len(ys) < 20 or len(np.unique(ys)) < 2:
            continue
        Xtr, Xte, ytr, yte = train_test_split(
            Xs, ys, test_size=0.3, random_state=seed + s, stratify=ys
        )
        clf = LogisticRegression(max_iter=400).fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        auc = float(roc_auc_score(yte, p)) if len(np.unique(yte)) > 1 else None
        brier = float(brier_score_loss(yte, p))
        site_rows.append(
            {
                "site_id": f"hospital_{s+1}",
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
                "prevalence": float(np.mean(yte)),
                "roc_auc": auc,
                "roc_auc_dp": _dp_noise(auc, epsilon_dp, rng) if auc is not None else None,
                "brier": brier,
                "brier_dp": _dp_noise(brier, epsilon_dp, rng),
            }
        )

    # Centralized pooled baseline for comparison
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    central = LogisticRegression(max_iter=400).fit(Xtr, ytr)
    pc = central.predict_proba(Xte)[:, 1]
    report = {
        "research_only": True,
        "not_production_fl": True,
        "n_sites": n_sites,
        "n_samples": n_samples,
        "epsilon_dp": epsilon_dp,
        "sites": site_rows,
        "centralized": {
            "roc_auc": float(roc_auc_score(yte, pc)),
            "brier": float(brier_score_loss(yte, pc)),
        },
        "disclaimer": (
            "Synthetic multi-site sandbox only — optional ε-DP is a teaching "
            "Laplace toy on metrics, not a formal privacy guarantee for PHI."
        ),
    }
    out = Path(out_dir or "reports/federated_sim")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "federated_sim_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":  # pragma: no cover
    p = run_federated_sim()
    print(p)
