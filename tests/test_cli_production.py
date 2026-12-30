"""CLI coverage for benchmark / predict / ingest (openhealth.cli 100% gate)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openhealth.cli import main
from preprocessing.data_source import DataSourceError


def test_cli_benchmark_success_flags(tmp_path, monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"selected_model": "logreg", "artifacts_dir": str(tmp_path)}

    monkeypatch.setattr("training.benchmark.run_benchmark", fake_run)
    rc = main(
        [
            "benchmark",
            "--config",
            "config/benchmark.yaml",
            "--data",
            "data/demo/ehr_data.csv",
            "--mode",
            "synthetic",
            "--dataset",
            "uci_heart",
            "--models",
            "logreg,xgboost",
            "--seed",
            "7",
            "--out",
            str(tmp_path / "out"),
            "--light",
            "--no-download",
        ]
    )
    assert rc == 0
    assert captured["models"] == ["logreg", "xgboost"]
    assert captured["light"] is True
    assert captured["download"] is False
    assert captured["seed"] == 7


def test_cli_benchmark_defaults(monkeypatch):
    def fake_run(**kwargs):
        assert kwargs["models"] is None
        assert kwargs["download"] is True
        return {"selected_model": "logreg", "artifacts_dir": "reports/benchmark/x"}

    monkeypatch.setattr("training.benchmark.run_benchmark", fake_run)
    assert main(["benchmark"]) == 0


def test_cli_benchmark_error(monkeypatch):
    def boom(**kwargs):
        raise DataSourceError("no real data")

    monkeypatch.setattr("training.benchmark.run_benchmark", boom)
    assert main(["benchmark", "--mode", "real"]) == 1


def test_cli_benchmark_missing_config():
    assert main(["benchmark", "--config", "no_such_benchmark.yaml"]) == 1


def test_cli_predict_json_file(tmp_path, monkeypatch):
    payload = tmp_path / "row.json"
    payload.write_text(json.dumps({"age": 50.0}), encoding="utf-8")
    monkeypatch.setattr("inference.predict.load_artifact", lambda *_a, **_k: {"model": None})
    monkeypatch.setattr(
        "inference.predict.predict_row",
        lambda features, art: {"risk_probability": 0.2, "n": len(features)},
    )
    assert main(["predict", "--json", str(payload)]) == 0


def test_cli_predict_inline_and_feature(monkeypatch):
    monkeypatch.setattr("inference.predict.load_artifact", lambda *_a, **_k: {})
    monkeypatch.setattr(
        "inference.predict.predict_row",
        lambda features, art: {"risk_probability": 0.4, "keys": sorted(features)},
    )
    assert main(["predict", "--json", '{"age": 40}', "--feature", "glucose=120"]) == 0


def test_cli_predict_long_inline_json(monkeypatch):
    monkeypatch.setattr("inference.predict.load_artifact", lambda *_a, **_k: {})
    monkeypatch.setattr(
        "inference.predict.predict_row",
        lambda features, art: {"n": len(features)},
    )
    payload = "{" + ",".join(f'"w7d_f{i}": {i}' for i in range(40)) + "}"
    assert len(payload) > 255
    assert main(["predict", "--json", payload]) == 0


def test_cli_predict_rejects_non_object_json():
    assert main(["predict", "--json", "[1, 2]"]) == 1


def test_cli_predict_feature_errors():
    assert main(["predict", "--feature", "nocolon"]) == 1
    assert main(["predict", "--feature", "=1"]) == 1
    assert main(["predict", "--feature", "age=not-a-number"]) == 1
    assert main(["predict"]) == 1


def test_cli_predict_invalid_json():
    assert main(["predict", "--json", "{"]) == 1


def test_cli_predict_missing_artifact(monkeypatch):
    def missing(*_a, **_k):
        raise FileNotFoundError("no model")

    monkeypatch.setattr("inference.predict.load_artifact", missing)
    assert main(["predict", "--json", '{"age": 1}']) == 1


def test_cli_ingest_success(tmp_path, tiny_csv):
    out = tmp_path / "cohort.csv"
    assert main(["ingest", "--input", str(tiny_csv), "--out", str(out), "--format", "longitudinal"]) == 0
    assert out.is_file()


def test_cli_ingest_missing_file(tmp_path):
    assert main(["ingest", "--input", str(tmp_path / "missing.csv")]) == 1
