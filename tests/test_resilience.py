"""Unit tests for openhealth.resilience + safe_serialize (100% openhealth gate)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from openhealth.resilience.artifact_trust import verify_artifact_against_trust_pack
from openhealth.resilience.membership_probe import educational_membership_gap
from openhealth.resilience.report import build_resilience_report, write_resilience_report
from openhealth.resilience.tabular_perturb import tabular_noise_stress_test
from openhealth.safe_serialize import (
    dump_artifact,
    load_artifact_checked,
    read_sidecar,
    warn_untrusted_pickle,
)


def _toy_model():
    X, y = make_classification(
        n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
    )
    clf = LogisticRegression(max_iter=200).fit(X, y)
    return clf, X, y


def test_warn_untrusted_pickle():
    with pytest.warns(UserWarning, match="pickle"):
        warn_untrusted_pickle("model.pkl")


def test_dump_load_sidecar_and_hash_mismatch(tmp_path: Path):
    art = {"model": "x", "feature_columns": ["a", "b"]}
    path = tmp_path / "m.pkl"
    dump_artifact(art, path)
    side = read_sidecar(path)
    assert side is not None
    assert side["sha256"]
    loaded = load_artifact_checked(path, expected_sha256=side["sha256"], warn=False)
    assert loaded["feature_columns"] == ["a", "b"]
    assert "_artifact_sha256" in loaded
    with pytest.raises(ValueError, match="hash mismatch"):
        load_artifact_checked(path, expected_sha256="deadbeef", warn=False)
    with pytest.raises(FileNotFoundError):
        load_artifact_checked(tmp_path / "missing.pkl", warn=False)
    bad = tmp_path / "notdict.pkl"
    import joblib

    joblib.dump([1, 2, 3], bad)
    with pytest.raises(TypeError):
        load_artifact_checked(bad, warn=False)
    assert read_sidecar(tmp_path / "none.pkl") is None


def test_dump_without_sidecar(tmp_path: Path):
    path = tmp_path / "m2.pkl"
    dump_artifact({"k": 1}, path, write_sidecar=False)
    assert not path.with_suffix(path.suffix + ".meta.json").is_file()


def test_tabular_noise_and_errors():
    clf, X, y = _toy_model()
    out = tabular_noise_stress_test(clf, X, y, n_repeats=2, noise_std=0.05)
    assert "baseline" in out
    assert out["n_repeats"] == 2
    with pytest.raises(ValueError):
        tabular_noise_stress_test(clf, X[:5], y, n_repeats=1)
    with pytest.raises(ValueError):
        tabular_noise_stress_test(clf, X, y, n_repeats=0)
    y1 = np.ones(len(X), dtype=int)
    out2 = tabular_noise_stress_test(clf, X, y1, n_repeats=1)
    assert out2["baseline"]["roc_auc"] is None


def test_membership_probe_and_errors():
    clf, X, y = _toy_model()
    gap = educational_membership_gap(clf, X[:40], X[40:])
    assert "abs_gap" in gap
    with pytest.raises(ValueError):
        educational_membership_gap(clf, X[:40], X[40:, :2])
    with pytest.raises(ValueError):
        educational_membership_gap(clf, X[:0], X[40:])
    with pytest.raises(ValueError):
        educational_membership_gap(clf, X[:40].ravel(), X[40:])


def test_verify_artifact_trust_pack(tmp_path: Path):
    art_path = tmp_path / "model.pkl"
    dump_artifact({"model": None, "feature_columns": []}, art_path, write_sidecar=True)
    side = read_sidecar(art_path)
    pack = {
        "artifacts": {
            "model.pkl": {"sha256": side["sha256"], "bytes": side["bytes"], "present": True}
        }
    }
    tp = tmp_path / "trust_pack.json"
    tp.write_text(json.dumps(pack), encoding="utf-8")
    ok = verify_artifact_against_trust_pack(art_path, tp)
    assert ok["ok"] is True
    pack2 = {"artifacts": {"model.pkl": {"sha256": "abc"}}}
    tp2 = tmp_path / "trust_pack2.json"
    tp2.write_text(json.dumps(pack2), encoding="utf-8")
    bad = verify_artifact_against_trust_pack(art_path, tp2)
    assert bad["ok"] is False
    pack3 = {"artifacts": {}}
    tp3 = tmp_path / "trust_pack3.json"
    tp3.write_text(json.dumps(pack3), encoding="utf-8")
    missing_key = verify_artifact_against_trust_pack(art_path, tp3)
    assert missing_key["ok"] is False
    with pytest.raises(FileNotFoundError):
        verify_artifact_against_trust_pack(tmp_path / "no.pkl", tp)
    with pytest.raises(FileNotFoundError):
        verify_artifact_against_trust_pack(art_path, tmp_path / "no.json")


def test_build_resilience_report_mocked(tmp_path: Path):
    clf, X, y = _toy_model()
    cols = [f"f{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=cols)
    y_s = pd.Series(y)
    art = {"model": clf, "feature_columns": cols}
    path = tmp_path / "model.pkl"
    dump_artifact(art, path)
    tp = tmp_path / "trust_pack.json"
    side = read_sidecar(path)
    tp.write_text(
        json.dumps({"artifacts": {"model.pkl": {"sha256": side["sha256"], "present": True}}}),
        encoding="utf-8",
    )

    def _split(a):
        n = len(X_df)
        mid = n // 2
        return X_df.iloc[:mid], X_df.iloc[mid:], y_s.iloc[:mid], y_s.iloc[mid:], np.arange(mid), np.arange(mid, n)

    # `_unpack_split` imports split_train_test_from_artifact lazily
    with patch(
        "training.reproduce_split.split_train_test_from_artifact",
        _split,
    ):
        report = build_resilience_report(
            artifact_path=path,
            trust_pack_path=tp,
            n_repeats=2,
        )
        report2 = build_resilience_report(
            artifact_path=path,
            trust_pack_path=tmp_path / "missing_pack.json",
            n_repeats=1,
        )
        report3 = build_resilience_report(artifact_path=path, trust_pack_path=None, n_repeats=1)
    assert report["research_only"] is True
    assert report["trust_pack_verify"]["ok"] is True
    assert report2["trust_pack_verify"] is None
    assert report3["trust_pack_verify"] is None
    out = write_resilience_report(report, tmp_path / "resilience_report.json")
    assert out.is_file()


def test_resilience_package_exports():
    import openhealth.resilience as r

    assert hasattr(r, "build_resilience_report")
    assert hasattr(r, "tabular_noise_stress_test")
