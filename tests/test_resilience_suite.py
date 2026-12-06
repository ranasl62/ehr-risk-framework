"""Cyber-resilience suite: evasion, poisoning, XAI RBO."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from openhealth.resilience.evasion import (
    clinical_flip_rate,
    evasion_stress_sweep,
    linf_perturb,
)
from openhealth.resilience.poisoning import feature_corrupt, label_flip, poisoning_sensitivity
from openhealth.resilience.suite import run_resilience_suite, write_suite_report
from openhealth.resilience.xai_stability import (
    mean_abs_shap_ranking,
    rank_biased_overlap,
    shap_stability_audit,
)


def test_evasion_sweep_and_flip_rate():
    X, y = make_classification(
        n_samples=100, n_features=6, n_informative=4, n_redundant=0, random_state=0
    )
    clf = LogisticRegression(max_iter=300).fit(X[:70], y[:70])
    out = evasion_stress_sweep(clf, X[70:], y[70:], epsilons=[0.0, 0.5], random_state=0)
    assert len(out["curve"]) == 2
    assert out["curve"][0]["epsilon"] == 0.0
    p0 = clf.predict_proba(X[70:])[:, 1]
    assert clinical_flip_rate(p0, p0) == 0.0
    assert clinical_flip_rate(np.array([]), np.array([])) == 0.0
    with pytest.raises(ValueError, match="epsilon"):
        linf_perturb(X[70:], epsilon=-0.1)
    with pytest.raises(ValueError, match="2D"):
        evasion_stress_sweep(clf, X[70:].ravel(), y[70:], epsilons=[0.0])
    y_flat = np.ones(len(X[70:]), dtype=int)
    flat = evasion_stress_sweep(clf, X[70:], y_flat, epsilons=[0.0], train_std=None)
    assert flat["baseline"]["roc_auc"] is None


def test_poisoning_and_rbo():
    X, y = make_classification(
        n_samples=120, n_features=5, n_informative=3, n_redundant=0, random_state=2
    )
    Xtr, Xte, ytr, yte = X[:80], X[80:], y[:80], y[80:]

    def fit_fn(Xa, ya):
        return LogisticRegression(max_iter=300).fit(Xa, ya)

    sens = poisoning_sensitivity(fit_fn, Xtr, ytr, Xte, yte, rates=[0.01, 0.05], random_state=0)
    assert len(sens["label_flip"]) == 2
    y2, mask = label_flip(ytr, 0.1, random_state=0)
    assert mask.sum() >= 1
    assert not np.array_equal(y2, ytr)
    with pytest.raises(ValueError, match="rate"):
        label_flip(ytr, 1.5)
    with pytest.raises(ValueError, match="rate"):
        feature_corrupt(Xtr, -0.1)
    assert feature_corrupt(Xtr, 0.0).shape == Xtr.shape

    assert rank_biased_overlap(["a", "b", "c"], ["a", "b", "c"], k=3) == 1.0
    assert 0.0 <= rank_biased_overlap(["a", "b", "c"], ["c", "b", "a"], k=3) <= 1.0
    assert rank_biased_overlap([], ["a"], k=3) == 0.0


def test_run_resilience_suite_logreg():
    X, y = make_classification(
        n_samples=100, n_features=5, n_informative=3, n_redundant=0, random_state=3
    )
    clf = LogisticRegression(max_iter=300).fit(X[:70], y[:70])
    names = [f"f{i}" for i in range(5)]
    report = run_resilience_suite(
        clf,
        X[:70],
        y[:70],
        X[70:],
        y[70:],
        feature_names=names,
        model_kind="logreg",
        run_poisoning=True,
        run_xai=False,  # keep unit test light / avoid shap variance
        random_state=0,
    )
    assert report["cyber_resilience_version"] == 2
    assert "evasion" in report
    assert "poisoning" in report
    assert report["poisoning"] is not None


def test_run_resilience_suite_rf_xgb_and_xai(tmp_path: Path):
    X, y = make_classification(
        n_samples=90, n_features=4, n_informative=3, n_redundant=0, random_state=4
    )
    clf = LogisticRegression(max_iter=300).fit(X[:60], y[:60])
    names = [f"f{i}" for i in range(4)]
    rf_report = run_resilience_suite(
        clf,
        X[:60],
        y[:60],
        X[60:],
        y[60:],
        feature_names=names,
        model_kind="random_forest",
        run_poisoning=True,
        run_xai=True,
        random_state=0,
        epsilons=[0.0, 0.5],
        poison_rates=[0.05],
    )
    assert rf_report["poisoning"] is not None
    assert rf_report["xai_stability"] is not None
    xgb_report = run_resilience_suite(
        clf,
        X[:60],
        y[:60],
        X[60:],
        y[60:],
        feature_names=names,
        model_kind="xgboost",
        run_poisoning=True,
        run_xai=False,
        random_state=1,
        poison_rates=[0.05],
    )
    assert xgb_report["model_kind"] == "xgboost"
    assert xgb_report["poisoning"] is not None
    with patch(
        "openhealth.resilience.suite.poisoning_sensitivity",
        side_effect=RuntimeError("poison boom"),
    ):
        poisoned = run_resilience_suite(
            clf,
            X[:60],
            y[:60],
            X[60:],
            y[60:],
            feature_names=names,
            run_poisoning=True,
            run_xai=False,
        )
    assert poisoned["poisoning"]["skipped"] is True
    with patch(
        "openhealth.resilience.suite.shap_stability_audit",
        side_effect=RuntimeError("xai boom"),
    ):
        xai_skip = run_resilience_suite(
            clf,
            X[:60],
            y[:60],
            X[60:],
            y[60:],
            feature_names=names,
            run_poisoning=False,
            run_xai=True,
        )
    assert xai_skip["xai_stability"]["skipped"] is True
    out = write_suite_report(rf_report, tmp_path / "suite.json")
    assert out.is_file()


def test_xai_stability_helpers():
    X, y = make_classification(
        n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=5
    )
    clf = LogisticRegression(max_iter=300).fit(X[:50], y[:50])
    names = [f"f{i}" for i in range(4)]
    ranking, mag = mean_abs_shap_ranking(clf, X[50:], names, max_rows=10, random_state=0)
    assert len(ranking) == 4
    assert mag.shape[0] == 4
    Xp = linf_perturb(X[50:], epsilon=0.5, random_state=0)
    audit = shap_stability_audit(clf, X[50:], Xp, names, k=3, max_rows=10, random_state=0)
    assert "rbo" in audit and "spearman_rho" in audit
    with pytest.raises(ValueError, match="feature_names"):
        shap_stability_audit(clf, X[50:], Xp, names[:-1])
    # Force coefficient fallback path when Explainer fails.
    with patch("shap.Explainer", side_effect=RuntimeError("no shap")):
        names2, coef_mag = mean_abs_shap_ranking(clf, X[50:], names, max_rows=5)
    assert len(names2) == 4
    assert coef_mag.shape[0] == 4
    # No coef_ fallback → re-raise.
    class _NoCoef:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    with patch("shap.Explainer", side_effect=RuntimeError("no shap")):
        with pytest.raises(RuntimeError, match="no shap"):
            mean_abs_shap_ranking(_NoCoef(), X[50:], names, max_rows=5)


def test_poisoning_safe_auc_single_class():
    from openhealth.resilience.poisoning import _safe_auc

    assert _safe_auc(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3])) is None
