"""Lightweight compare API smoke (single model)."""

import json

from fastapi.testclient import TestClient

from api.main import app
from openhealth.compare import available_models, compare_models


def _isolate_shared_reports(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr("openhealth.compare.REPORTS_DIR", reports)
    monkeypatch.setattr("utils.config.REPORTS_DIR", reports)
    monkeypatch.setattr("utils.config.TRAINING_MANIFEST_PATH", reports / "training_manifest.json")
    monkeypatch.setattr("utils.config.EVALUATION_REPORT_PATH", reports / "evaluation_report.json")
    monkeypatch.setattr("utils.config.FEATURE_IMPORTANCE_PATH", reports / "feature_importance.json")
    monkeypatch.setattr("training.train.TRAINING_MANIFEST_PATH", reports / "training_manifest.json")
    monkeypatch.setattr("training.train.EVALUATION_REPORT_PATH", reports / "evaluation_report.json")
    monkeypatch.setattr("training.train.FEATURE_IMPORTANCE_PATH", reports / "feature_importance.json")
    monkeypatch.setattr("openhealth.compare.MODEL_PATH", tmp_path / "model.pkl")
    return reports


def test_available_models_includes_logreg():
    assert "logreg" in available_models()


def test_compare_single_model_promotes(tmp_path, monkeypatch):
    monkeypatch.setattr("openhealth.compare.MODEL_PATH", tmp_path / "model.pkl")
    summary = compare_models(
        data_path="data/raw/ehr_data.csv",
        data_format="longitudinal",
        models=["logreg"],
        calibrate=False,
        split_by_patient=True,
        windows_days=(7, 30, 180),
        out_dir=tmp_path / "compare",
        promote_best=True,
    )
    assert summary["selected_model"] == "logreg"
    assert summary["comparison"][0]["selected"] is True
    assert (tmp_path / "model.pkl").is_file()


def test_compare_isolated_out_dir_does_not_overwrite_shared_reports(tmp_path, monkeypatch):
    reports = _isolate_shared_reports(tmp_path, monkeypatch)
    marker = reports / "model_comparison.json"
    marker.write_text('{"keep": true}\n', encoding="utf-8")
    compare_models(
        data_path="data/raw/ehr_data.csv",
        models=["logreg"],
        windows_days=(7, 30),
        out_dir=tmp_path / "isolated",
        promote_best=True,
    )
    assert json.loads(marker.read_text(encoding="utf-8")) == {"keep": True}
    assert not (reports / "evaluation_report.json").exists()
    assert not (reports / "training_manifest.json").exists()


def test_compare_default_out_dir_writes_shared_reports(tmp_path, monkeypatch):
    reports = _isolate_shared_reports(tmp_path, monkeypatch)
    summary = compare_models(
        data_path="data/raw/ehr_data.csv",
        models=["logreg", "random_forest"],
        windows_days=(7, 30),
        promote_best=True,
    )
    assert summary["selected_model"] in {"logreg", "random_forest"}
    written = json.loads((reports / "model_comparison.json").read_text(encoding="utf-8"))
    assert written["data_path"] == "data/raw/ehr_data.csv"
    manifest = json.loads((reports / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_kind"] == summary["selected_model"]
    assert (reports / "evaluation_report.json").is_file()
    assert (reports / "feature_importance.json").is_file()


def test_compare_without_promote_restores_shared_reports(tmp_path, monkeypatch):
    reports = _isolate_shared_reports(tmp_path, monkeypatch)
    manifest = reports / "training_manifest.json"
    manifest.write_text('{"model_kind": "kept"}\n', encoding="utf-8")
    compare_models(
        data_path="data/raw/ehr_data.csv",
        models=["logreg"],
        windows_days=(7, 30),
        promote_best=False,
    )
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"model_kind": "kept"}


def test_compare_empty_model_list_restores_shared_reports(tmp_path, monkeypatch):
    reports = _isolate_shared_reports(tmp_path, monkeypatch)
    compare_models(
        data_path="data/raw/ehr_data.csv",
        models=[],
        windows_days=(7, 30),
        promote_best=True,
    )
    assert not (reports / "training_manifest.json").exists()


def test_available_models_with_lightgbm(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "lightgbm", types.ModuleType("lightgbm"))
    assert "lightgbm" in available_models()


def test_available_models_without_lightgbm(monkeypatch):
    import builtins
    import sys

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    monkeypatch.delitem(sys.modules, "lightgbm", raising=False)
    assert "lightgbm" not in available_models()


def test_compare_job_endpoint_queues():
    client = TestClient(app)
    # May 409 if another job running — accept 200 or 409
    r = client.post(
        "/v1/jobs/compare",
        json={
            "data_path": "data/raw/ehr_data.csv",
            "data_format": "longitudinal",
            "models": ["logreg"],
            "calibrate": False,
            "split_by_patient": True,
            "windows_days": [180],
            "promote_best": False,
        },
    )
    assert r.status_code in (200, 409)
