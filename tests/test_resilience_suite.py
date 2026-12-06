"""Cyber-resilience suite: evasion, poisoning, XAI RBO."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from openhealth.resilience.evasion import clinical_flip_rate, evasion_stress_sweep
from openhealth.resilience.poisoning import label_flip, poisoning_sensitivity
from openhealth.resilience.suite import run_resilience_suite
from openhealth.resilience.xai_stability import rank_biased_overlap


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

    assert rank_biased_overlap(["a", "b", "c"], ["a", "b", "c"], k=3) == 1.0
    assert 0.0 <= rank_biased_overlap(["a", "b", "c"], ["c", "b", "a"], k=3) <= 1.0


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
