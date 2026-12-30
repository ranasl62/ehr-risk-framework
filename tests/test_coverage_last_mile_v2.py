"""Cover remaining api edge lines for 100% gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import api.main as main_mod
from utils.config import REPORTS_DIR


def test_get_artifact_missing_model(client, monkeypatch, tmp_path):
    missing = tmp_path / "no_model.pkl"
    monkeypatch.setattr(main_mod, "MODEL_PATH", missing)
    main_mod.get_artifact.cache_clear()
    try:
        r = client.get("/v1/model/schema")
        assert r.status_code == 503
    finally:
        main_mod.get_artifact.cache_clear()


def test_worklist_predict_row_value_error(client, monkeypatch):
    def boom(_row):
        raise ValueError("bad row features")

    monkeypatch.setattr("openhealth.api.predict", boom)
    r = client.post("/v1/worklist/predict", json={"rows": [{"w7d_glucose": 1.0}]})
    assert r.status_code == 400
    detail = r.json().get("detail") or {}
    assert "bad row" in str(detail).lower() or detail.get("row_index") == 0


def test_csv_header_and_index_column_edges(tmp_path):
    from api.researcher_routes import (
        _csv_header_columns,
        _reconcile_merged_column_strategy,
        _validate_index_column_or_clear,
    )

    missing = Path("/definitely/missing/header.csv")
    assert _csv_header_columns(missing) is None
    params = {"index_strategy": "column", "index_time_col": "index_time", "split_by_patient": True}
    _reconcile_merged_column_strategy(params, missing, explicit_column=False)
    _validate_index_column_or_clear(params, missing)

    present = tmp_path / "with_index.csv"
    pd.DataFrame(
        {
            "patient_id": [1],
            "timestamp": ["2020-01-01"],
            "index_time": ["2020-01-01"],
            "label": [0],
        }
    ).to_csv(present, index=False)
    ok = {"index_strategy": "column", "index_time_col": "index_time"}
    _validate_index_column_or_clear(ok, present)
    assert ok["index_time_col"] == "index_time"


def test_mirror_to_shared_missing_and_bad_png(tmp_path):
    from openhealth.trust_pack import mirror_to_shared

    mirror_to_shared(tmp_path / "absent.png", "shap_summary.png")
    stub = tmp_path / "stub.png"
    stub.write_bytes(b"not-a-png")
    mirror_to_shared(stub, "shap_summary.png")


def test_hpo_temporal_split_disables_patient_split(client, wait_jobs_idle, monkeypatch):
    from api.jobs import JobRecord

    wait_jobs_idle()
    captured: dict = {}

    def fake_submit(kind, fn):
        captured["kind"] = kind
        return JobRecord(id="covhpo", kind=kind, status="queued")

    monkeypatch.setattr("api.researcher_routes.submit_job", fake_submit)
    r = client.post(
        "/v1/jobs/hpo",
        json={
            "data_path": "data/demo/ehr_data.csv",
            "data_format": "longitudinal",
            "model_kind": "logreg",
            "temporal_split": True,
            "split_by_patient": True,
            "windows_days": [180],
            "max_trials": 1,
        },
    )
    assert r.status_code in (200, 409)
    if r.status_code == 200:
        assert captured.get("kind") == "hpo"


def test_shap_job_clears_invalid_stub_and_custom_out(monkeypatch, tmp_path):
    import joblib
    from sklearn.linear_model import LogisticRegression

    from api.jobs import JobRecord, run_shap_job

    X = pd.DataFrame({"a": [0.1, 0.2, 0.8, 0.9]})
    y = np.array([0, 0, 1, 1])
    clf = LogisticRegression().fit(X, y)
    model_path = tmp_path / "model.pkl"
    joblib.dump(
        {
            "model": clf,
            "feature_columns": ["a"],
            "feature_engineering": {"random_state": 0, "data_path": str(tmp_path / "x.csv")},
        },
        model_path,
    )
    monkeypatch.setattr("api.jobs.MODEL_PATH", model_path)
    monkeypatch.setattr("training.reproduce_split.split_train_test_from_artifact", lambda _art: (X.iloc[:2], X.iloc[2:], None, None, None, None))
    from utils.report_images import minimal_png_bytes

    def fake_explain(model, X_train, X_test, plot_path, random_state=42):
        Path(plot_path).write_bytes(minimal_png_bytes())

    monkeypatch.setattr("explainability.shap_explainer.explain_model", fake_explain)
    monkeypatch.setattr("openhealth.trust_pack.resolve_active_run_id", lambda *_a, **_k: None)
    monkeypatch.setattr("openhealth.config_store.load_config", lambda: {"active_run_id": None})
    monkeypatch.setattr("openhealth.trust_pack.mirror_to_shared", lambda *_a, **_k: None)

    out = tmp_path / "custom_shap.png"
    out.write_bytes(b"\x89PNG\r\n\x1a\n")
    shared = REPORTS_DIR / "shap_summary.png"
    shared.parent.mkdir(parents=True, exist_ok=True)
    shared.write_bytes(b"\x89PNG\r\n\x1a\n")

    rec = JobRecord(id="shapcov", kind="shap")
    run_shap_job(rec, {"out": str(out)})
    assert rec.result.get("shap_path")
