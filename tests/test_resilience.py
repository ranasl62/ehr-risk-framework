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
from openhealth.resilience.bounded_perturb import (
    bounded_linf_feature_attack,
    bounded_linf_stress_test,
)
from openhealth.resilience.input_guard import (
    AnomalyScreener,
    abstain_by_anomaly,
    evaluate_input_guards,
    fit_percentile_bounds,
)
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
    clf, X, y = _toy_model()
    art = {"model": clf, "feature_columns": ["a", "b", "c", "d"]}
    path = dump_artifact(art, tmp_path / "m.skops")
    side = read_sidecar(path)
    assert side is not None
    assert side["sha256"]
    loaded = load_artifact_checked(path, expected_sha256=side["sha256"], warn=False)
    assert loaded["feature_columns"] == ["a", "b", "c", "d"]
    assert "_artifact_sha256" in loaded
    with pytest.raises(ValueError, match="hash mismatch"):
        load_artifact_checked(path, expected_sha256="deadbeef", warn=False)
    with pytest.raises(FileNotFoundError):
        load_artifact_checked(tmp_path / "missing.skops", warn=False)
    bad = tmp_path / "notdict.pkl"
    import joblib

    joblib.dump([1, 2, 3], bad)
    with pytest.raises((TypeError, ValueError)):
        load_artifact_checked(bad, warn=False, allow_unsafe_pickle=True)
    assert read_sidecar(tmp_path / "none.pkl") is None


def test_dump_without_sidecar(tmp_path: Path):
    clf, _, _ = _toy_model()
    path = dump_artifact(
        {"model": clf, "feature_columns": ["a"]},
        tmp_path / "m2.skops",
        write_sidecar=False,
    )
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


def test_bounded_linf_and_input_guards():
    clf, X, y = _toy_model()
    X_tr, X_te = X[:50], X[50:]
    y_te = y[50:]
    atk = bounded_linf_feature_attack(X_te, epsilon=0.5, random_state=1)
    assert atk.shape == X_te.shape
    assert not np.allclose(atk, X_te)
    stress = bounded_linf_stress_test(clf, X_te, y_te, epsilon=0.5, random_state=1)
    assert "delta_roc_auc" in stress
    assert stress["epsilon_z"] == 0.5
    with pytest.raises(ValueError):
        bounded_linf_feature_attack(X_te, epsilon=-0.1)
    with pytest.raises(ValueError):
        bounded_linf_feature_attack(X_te.ravel(), epsilon=0.1)
    with pytest.raises(ValueError):
        bounded_linf_feature_attack(
            X_te, epsilon=0.1, train_mean=np.zeros(1), train_std=np.ones(1)
        )
    with pytest.raises(ValueError):
        bounded_linf_stress_test(clf, X_te[:5], y_te, epsilon=0.1)
    y1 = np.ones(len(X_te), dtype=int)
    stress_flat = bounded_linf_stress_test(clf, X_te, y1, epsilon=0.1, random_state=0)
    assert stress_flat["baseline"]["roc_auc"] is None

    bounds = fit_percentile_bounds(X_tr)
    assert bounds.shape == (X_tr.shape[1], 2)
    with pytest.raises(ValueError):
        fit_percentile_bounds(X_tr.ravel())
    with pytest.raises(ValueError):
        fit_percentile_bounds(X_tr, lower=0.9, upper=0.1)
    from openhealth.resilience.input_guard import clip_to_bounds

    clipped, stats = clip_to_bounds(X_te, bounds)
    assert clipped.shape == X_te.shape
    assert "n_cells_clipped" in stats
    with pytest.raises(ValueError):
        clip_to_bounds(X_te, bounds[:1])
    with pytest.raises(ValueError):
        AnomalyScreener(contamination=0.9)
    with pytest.raises(ValueError):
        AnomalyScreener(contamination=0.1).fit(np.zeros((0, 4)))
    bare = AnomalyScreener(contamination=0.1)
    with pytest.raises(RuntimeError):
        bare.scores(X_te)
    screener = AnomalyScreener(contamination=0.1, random_state=0).fit(X_tr)
    flags = screener.flag(X_te)
    assert flags.dtype == bool and len(flags) == len(X_te)
    keep = abstain_by_anomaly(screener.scores(X_te), keep_frac=0.8)
    assert keep.sum() >= 1
    with pytest.raises(ValueError):
        abstain_by_anomaly(np.array([]), keep_frac=0.8)
    with pytest.raises(ValueError):
        abstain_by_anomaly(screener.scores(X_te), keep_frac=0.0)
    guards = evaluate_input_guards(clf, X_tr, X_te, y_te, contamination=0.1, keep_frac=0.8)
    assert "abstention" in guards and "anomaly_screen" in guards
    assert guards["abstention"]["coverage"] == pytest.approx(0.8, abs=0.15)
    with pytest.raises(ValueError):
        evaluate_input_guards(clf, X_tr, X_te[:, :2], y_te)
    with pytest.raises(ValueError):
        evaluate_input_guards(clf, X_tr, X_te, y_te[:5])


def test_verify_artifact_trust_pack(tmp_path: Path):
    clf, _, _ = _toy_model()
    art_path = dump_artifact(
        {"model": clf, "feature_columns": ["a", "b", "c", "d"]},
        tmp_path / "model.skops",
        write_sidecar=True,
    )
    side = read_sidecar(art_path)
    pack = {
        "artifacts": {
            "model.skops": {"sha256": side["sha256"], "bytes": side["bytes"], "present": True}
        }
    }
    tp = tmp_path / "trust_pack.json"
    tp.write_text(json.dumps(pack), encoding="utf-8")
    ok = verify_artifact_against_trust_pack(art_path, tp)
    assert ok["ok"] is True
    pack2 = {"artifacts": {"model.skops": {"sha256": "abc"}}}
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
        verify_artifact_against_trust_pack(tmp_path / "no.skops", tp)
    with pytest.raises(FileNotFoundError):
        verify_artifact_against_trust_pack(art_path, tmp_path / "no.json")


def test_build_resilience_report_mocked(tmp_path: Path):
    clf, X, y = _toy_model()
    cols = [f"f{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=cols)
    y_s = pd.Series(y)
    art = {"model": clf, "feature_columns": cols, "model_kind": "logreg"}
    path = dump_artifact(art, tmp_path / "model.skops")
    tp = tmp_path / "trust_pack.json"
    side = read_sidecar(path)
    tp.write_text(
        json.dumps({"artifacts": {"model.skops": {"sha256": side["sha256"], "present": True}}}),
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
            run_poisoning=False,
            run_xai=False,
        )
        report2 = build_resilience_report(
            artifact_path=path,
            trust_pack_path=tmp_path / "missing_pack.json",
            n_repeats=1,
            run_poisoning=False,
            run_xai=False,
        )
        report3 = build_resilience_report(
            artifact_path=path,
            trust_pack_path=None,
            n_repeats=1,
            run_poisoning=False,
            run_xai=False,
        )
    assert report["research_only"] is True
    assert report["cyber_resilience_version"] == 2
    assert report["trust_pack_verify"]["ok"] is True
    assert "bounded_linf_stress" in report
    assert "input_integrity" in report
    assert report2["trust_pack_verify"] is None
    assert report3["trust_pack_verify"] is None
    out = write_resilience_report(report, tmp_path / "resilience_report.json")
    assert out.is_file()


def test_resilience_package_exports():
    import openhealth.resilience as r

    assert hasattr(r, "build_resilience_report")
    assert hasattr(r, "tabular_noise_stress_test")
    assert hasattr(r, "bounded_linf_stress_test")
    assert hasattr(r, "evaluate_input_guards")
    assert hasattr(r, "AnomalyScreener")


def test_safe_serialize_sidecar_edges_and_resolve(tmp_path: Path):
    import pandas as pd

    from openhealth.safe_serialize import dump_artifact, load_artifact_checked, resolve_artifact_path

    clf, _, _ = _toy_model()
    big = np.arange(100, dtype=float)
    art = {
        "model": clf,
        "feature_columns": ["a", "b", "c", "d"],
        "shap_background": pd.DataFrame({"a": [1.0, 2.0]}),
        "extra_series": pd.Series([1, 2, 3], name="s"),
        "extra_small": np.arange(4),
        "extra_big": big,
        "weird": object(),
    }
    path = dump_artifact(art, tmp_path / "noext")
    assert path.suffix == ".skops" or str(path).endswith(".skops")
    loaded = load_artifact_checked(path)
    assert "feature_columns" in loaded

    # Prefer sibling .skops when .pkl path is requested but only skops exists.
    pkl_alias = path.with_suffix(".pkl")
    again = load_artifact_checked(pkl_alias)
    assert again["_artifact_path"]

    with pytest.raises(FileNotFoundError):
        load_artifact_checked(tmp_path / "missing.pkl")
    with pytest.raises(TypeError, match="dict artifact"):
        dump_artifact({"feature_columns": ["a"]}, tmp_path / "bad.skops")
    bare = dump_artifact(
        {"model": clf, "feature_columns": ["a", "b", "c", "d"]},
        tmp_path / "bare.skops",
        write_sidecar=False,
    )
    with pytest.raises(ValueError, match="No expected SHA-256"):
        load_artifact_checked(bare, require_hash=True)

    resolved = resolve_artifact_path(tmp_path / "nope.pkl")
    assert resolved.suffix in {".pkl", ".skops"}


def test_artifact_trust_explicit_key(tmp_path: Path):
    clf, _, _ = _toy_model()
    art_path = dump_artifact(
        {"model": clf, "feature_columns": ["a", "b", "c", "d"]},
        tmp_path / "model.skops",
    )
    side = read_sidecar(art_path)
    pack = {
        "artifacts": {
            "custom_key": {"sha256": side["sha256"], "bytes": side["bytes"], "present": True}
        }
    }
    tp = tmp_path / "trust_pack.json"
    tp.write_text(json.dumps(pack), encoding="utf-8")
    ok = verify_artifact_against_trust_pack(art_path, tp, artifact_key="custom_key")
    assert ok["ok"] is True


def test_build_resilience_report_pickle_fallback_and_custom_guards(tmp_path: Path):
    clf, X, y = _toy_model()
    cols = [f"f{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=cols)
    y_s = pd.Series(y)
    path = dump_artifact(
        {"model": clf, "feature_columns": cols, "model_kind": "logreg"},
        tmp_path / "model.skops",
    )

    def _split(a):
        n = len(X_df)
        mid = n // 2
        return X_df.iloc[:mid], X_df.iloc[mid:], y_s.iloc[:mid], y_s.iloc[mid:], np.arange(mid), np.arange(mid, n)

    real_load = load_artifact_checked
    calls = {"n": 0}

    def _load_once(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("force fallback")
        return real_load(*a, **k)

    with patch("training.reproduce_split.split_train_test_from_artifact", _split):
        with patch("openhealth.resilience.report.load_artifact_checked", side_effect=_load_once):
            report = build_resilience_report(
                artifact_path=path,
                trust_pack_path=None,
                n_repeats=1,
                run_poisoning=False,
                run_xai=False,
                anomaly_contamination=0.1,
                abstain_keep_frac=0.7,
            )
    assert calls["n"] >= 2
    assert report["input_integrity"]["abstention"]["coverage"] == pytest.approx(0.7, abs=0.2)


def test_input_guard_single_class_auc():
    from openhealth.resilience.input_guard import _safe_auc

    assert _safe_auc(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])) is None
