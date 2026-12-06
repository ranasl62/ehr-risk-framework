"""skops serialization + SHA-256 fail-closed loads."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from openhealth.safe_serialize import dump_artifact, load_artifact_checked, read_sidecar


def _art():
    X, y = make_classification(
        n_samples=60, n_features=4, n_informative=3, n_redundant=0, random_state=0
    )
    clf = LogisticRegression(max_iter=200).fit(X, y)
    return {
        "model": clf,
        "feature_columns": [f"f{i}" for i in range(4)],
        "model_kind": "logreg",
        "dataset_sha256": "abc123",
    }


def test_skops_roundtrip(tmp_path: Path):
    path = dump_artifact(_art(), tmp_path / "model.skops")
    assert path.suffix == ".skops"
    side = read_sidecar(path)
    assert side is not None
    assert side["format"] == "skops"
    assert side["sha256"]
    loaded = load_artifact_checked(path, expected_sha256=side["sha256"])
    assert loaded["feature_columns"] == [f"f{i}" for i in range(4)]
    assert loaded["dataset_sha256"] == "abc123"
    assert loaded["_artifact_sha256"] == side["sha256"]


def test_pkl_requires_allow_flag(tmp_path: Path):
    art = _art()
    pkl = tmp_path / "legacy.pkl"
    dump_artifact(art, pkl, allow_unsafe_pickle=True, prefer_skops=False)
    assert pkl.is_file()
    with pytest.raises(ValueError, match="allow_unsafe_pickle"):
        load_artifact_checked(pkl, allow_unsafe_pickle=False)
    loaded = load_artifact_checked(pkl, allow_unsafe_pickle=True)
    assert "model" in loaded


def test_hash_mismatch_fail_closed(tmp_path: Path):
    path = dump_artifact(_art(), tmp_path / "m.skops")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_artifact_checked(path, expected_sha256="deadbeef")


def test_pkl_path_rewrites_to_skops(tmp_path: Path):
    out = dump_artifact(_art(), tmp_path / "model.pkl")
    assert out.suffix == ".skops"
    assert out.is_file()
