"""Full cyber-resilience suite runner (evasion + poisoning + XAI + guards)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from openhealth.resilience.bounded_perturb import bounded_linf_stress_test
from openhealth.resilience.evasion import evasion_stress_sweep, linf_perturb
from openhealth.resilience.input_guard import evaluate_input_guards
from openhealth.resilience.poisoning import poisoning_sensitivity
from openhealth.resilience.xai_stability import shap_stability_audit
from utils.json_safe import json_safe


def _default_fit_fn(model_kind: str) -> Callable[[np.ndarray, np.ndarray], Any]:
    kind = (model_kind or "logreg").lower()

    def fit_logreg(X: np.ndarray, y: np.ndarray):
        return LogisticRegression(max_iter=500).fit(X, y)

    def fit_rf(X: np.ndarray, y: np.ndarray):
        return RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)

    def fit_xgb(X: np.ndarray, y: np.ndarray):
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            verbosity=0,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=0,
        ).fit(X, y)

    if kind in {"rf", "random_forest", "randomforest"}:
        return fit_rf
    if kind in {"xgb", "xgboost"}:
        return fit_xgb
    return fit_logreg


def run_resilience_suite(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    feature_names: list[str] | None = None,
    model_kind: str = "logreg",
    epsilons: list[float] | None = None,
    poison_rates: list[float] | None = None,
    epsilon_xai: float = 0.5,
    random_state: int = 0,
    run_poisoning: bool = True,
    run_xai: bool = True,
) -> dict[str, Any]:
    """Execute v2 cyber-resilience probes for LR / RF / XGBoost-compatible models."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).astype(int)
    X_test = np.asarray(X_test, dtype=float)
    y_test = np.asarray(y_test).astype(int)
    names = feature_names or [f"f{i}" for i in range(X_test.shape[1])]
    eps_list = epsilons or [0.0, 0.25, 0.5, 1.0]
    rates = poison_rates or [0.01, 0.05, 0.10]
    train_std = np.nanstd(X_train, axis=0)

    evasion = evasion_stress_sweep(
        model,
        X_test,
        y_test,
        epsilons=eps_list,
        train_std=train_std,
        random_state=random_state,
    )
    linf = bounded_linf_stress_test(
        model,
        X_test,
        y_test,
        epsilon=0.5,
        train_mean=np.nanmean(X_train, axis=0),
        train_std=train_std,
        random_state=random_state,
    )
    guards = evaluate_input_guards(
        model, X_train, X_test, y_test, random_state=random_state
    )

    poison = None
    if run_poisoning:
        try:
            poison = poisoning_sensitivity(
                _default_fit_fn(model_kind),
                X_train,
                y_train,
                X_test,
                y_test,
                rates=rates,
                random_state=random_state,
            )
        except Exception as e:
            poison = {"error": str(e), "skipped": True}

    xai = None
    if run_xai:
        try:
            X_atk = linf_perturb(
                X_test, epsilon=epsilon_xai, train_std=train_std, random_state=random_state
            )
            xai = shap_stability_audit(
                model, X_test, X_atk, names, k=5, random_state=random_state
            )
        except Exception as e:
            xai = {"error": str(e), "skipped": True}

    return {
        "research_only": True,
        "not_a_security_product": True,
        "cyber_resilience_version": 2,
        "model_kind": model_kind,
        "evasion": evasion,
        "bounded_linf_stress": linf,
        "input_integrity": guards,
        "poisoning": poison,
        "xai_stability": xai,
        "scope_note": (
            "Trustworthy CVD cyber-resilience evaluation helpers for research. "
            "Not hospital cybersecurity, SaMD, or SOC tooling."
        ),
    }


def write_suite_report(report: dict[str, Any], out_path: Path | str) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(report), indent=2), encoding="utf-8")
    return path
