"""Plausibility, poison guard, and abstention decision tests."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from inference.abstention import batch_decide, decide_abstention
from inference.predict import predict_row
from preprocessing.plausibility import check_feature_plausibility, multivariate_sbp_dbp_rule
from preprocessing.poison_guard import PoisonGuard


def test_plausibility_flags_extreme_sbp():
    out = check_feature_plausibility({"age": 55, "sbp": 400})
    assert out["ok"] is False
    assert out["n_flagged"] >= 1


def test_multivariate_bp_rule():
    bad = multivariate_sbp_dbp_rule({"sbp": 100, "dbp": 120})
    assert bad is not None
    ok = multivariate_sbp_dbp_rule({"sbp": 120, "dbp": 80})
    assert ok is None


def test_abstention_decisions():
    accept = decide_abstention(probability=0.82, plausibility_ok=True)
    assert accept["decision"] == "ACCEPT"
    defer = decide_abstention(probability=0.5, plausibility_ok=True)
    assert defer["decision"] == "DEFER_TO_CLINICIAN"
    defer2 = decide_abstention(probability=0.9, plausibility_ok=False)
    assert defer2["decision"] == "DEFER_TO_CLINICIAN"
    assert "physiological_plausibility" in defer2["reasons"]


def test_poison_guard_and_batch():
    X, y = make_classification(
        n_samples=120, n_features=5, n_informative=3, n_redundant=0, random_state=1
    )
    guard = PoisonGuard(contamination=0.1, random_state=0).fit(X[:80])
    ev = guard.evaluate(X[80:])
    assert ev["n_rows"] == 40
    assert "flag_rate" in ev
    probs = np.linspace(0.1, 0.9, 10)
    batch = batch_decide(probs, plausibility_row_flags=np.zeros(10, dtype=bool))
    assert batch["n_rows"] == 10
    assert batch["n_defer"] >= 1


def test_predict_row_includes_decision():
    X, y = make_classification(
        n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
    )
    clf = LogisticRegression(max_iter=200).fit(X, y)
    cols = [f"f{i}" for i in range(4)]
    art = {"model": clf, "feature_columns": cols, "_artifact_sha256": "abc", "artifact_format": "skops"}
    feats = {c: float(X[0, i]) for i, c in enumerate(cols)}
    out = predict_row(feats, artifact=art)
    assert "decision" in out
    assert out["decision"] in {"ACCEPT", "DEFER_TO_CLINICIAN"}
    assert out["artifact_sha256"] == "abc"
