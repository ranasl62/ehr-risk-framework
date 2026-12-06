"""Unsupervised outlier / poisoning screener (Isolation Forest + Mahalanobis).

Research evaluation helper for synthetic / demo matrices. Never run on PHI.
Not a cybersecurity product.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer


class PoisonGuard:
    """Fit on clean training features; score eval rows for OOD / poison risk."""

    def __init__(
        self,
        *,
        contamination: float = 0.05,
        random_state: int = 0,
        mahalanobis_quantile: float = 0.99,
    ):
        if not (0.0 < contamination < 0.5):
            raise ValueError("contamination must be in (0, 0.5)")
        self.contamination = contamination
        self.random_state = random_state
        self.mahalanobis_quantile = mahalanobis_quantile
        self._imputer = SimpleImputer(strategy="median")
        self._iso = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )
        self._cov = EmpiricalCovariance()
        self.iso_threshold_: float | None = None
        self.maha_threshold_: float | None = None

    def fit(self, X: np.ndarray) -> PoisonGuard:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < 5:
            raise ValueError("PoisonGuard.fit needs >=5 rows, 2D")
        Xt = self._imputer.fit_transform(X)
        self._iso.fit(Xt)
        iso_scores = -self._iso.score_samples(Xt)
        self.iso_threshold_ = float(np.quantile(iso_scores, 1.0 - self.contamination))
        self._cov.fit(Xt)
        maha = self._cov.mahalanobis(Xt)
        self.maha_threshold_ = float(np.quantile(maha, self.mahalanobis_quantile))
        return self

    def scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if self.iso_threshold_ is None or self.maha_threshold_ is None:
            raise RuntimeError("PoisonGuard.fit() required first")
        Xt = self._imputer.transform(np.asarray(X, dtype=float))
        iso = -self._iso.score_samples(Xt)
        maha = self._cov.mahalanobis(Xt)
        return {"isolation": iso, "mahalanobis": maha}

    def flag(self, X: np.ndarray) -> np.ndarray:
        s = self.scores(X)
        return (s["isolation"] >= float(self.iso_threshold_)) | (
            s["mahalanobis"] >= float(self.maha_threshold_)
        )

    def evaluate(self, X: np.ndarray) -> dict[str, Any]:
        flags = self.flag(X)
        s = self.scores(X)
        return {
            "n_rows": int(len(X)),
            "n_flagged": int(flags.sum()),
            "flag_rate": float(flags.mean()) if len(flags) else 0.0,
            "iso_threshold": self.iso_threshold_,
            "maha_threshold": self.maha_threshold_,
            "mean_isolation_score": float(np.mean(s["isolation"])) if len(flags) else None,
            "mean_mahalanobis": float(np.mean(s["mahalanobis"])) if len(flags) else None,
            "disclaimer": (
                "Unsupervised research screener only — not a production poison "
                "detector and not for real patient data."
            ),
        }
