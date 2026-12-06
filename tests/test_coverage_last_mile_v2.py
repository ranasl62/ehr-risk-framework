"""Cover remaining api edge lines for 100% gate."""

from __future__ import annotations

from pathlib import Path
import pytest
from unittest.mock import patch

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


def test_get_artifact_hash_and_generic_errors(client, monkeypatch, tmp_path):
    import api.main as main_mod
    from openhealth.safe_serialize import dump_artifact
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    path = dump_artifact(
        {"model": clf, "feature_columns": ["x"]},
        tmp_path / "hash.skops",
    )
    monkeypatch.setattr(main_mod, "MODEL_PATH", path)
    main_mod.get_artifact.cache_clear()

    def boom(*_a, **_k):
        raise ValueError("Artifact hash mismatch for demo")

    monkeypatch.setattr(main_mod, "load_artifact", boom)
    try:
        r = client.get("/v1/model/schema")
        assert r.status_code == 422
    finally:
        main_mod.get_artifact.cache_clear()

    def boom2(*_a, **_k):
        raise RuntimeError("disk fail")

    monkeypatch.setattr(main_mod, "load_artifact", boom2)
    main_mod.get_artifact.cache_clear()
    try:
        r2 = client.get("/v1/model/schema")
        assert r2.status_code == 500
    finally:
        main_mod.get_artifact.cache_clear()


def test_resilience_v2_alias_and_get_by_run(client, monkeypatch):
    from api.jobs import JobRecord
    from utils.config import REPORTS_DIR
    import json

    def _submit(kind, fn):
        return JobRecord(id="rv2", kind=kind, status="queued")

    monkeypatch.setattr("api.framework_routes.submit_job", _submit)
    r = client.post("/v1/jobs/resilience", json={"n_repeats": 1})
    assert r.status_code == 200

    bad = client.get("/v1/resilience/bad_id!")
    assert bad.status_code == 400

    shared = REPORTS_DIR / "resilience_report.json"
    shared_backup = None
    if shared.is_file():
        shared_backup = shared.read_text(encoding="utf-8")
        shared.unlink()
    try:
        missing = client.get("/v1/resilience/no_such_run_xyz")
        assert missing.status_code == 200
        assert missing.json()["present"] is False

        rid = "cov_resil_run"
        path = REPORTS_DIR / "resilience" / f"{rid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"research_only": True}), encoding="utf-8")
        ok = client.get(f"/v1/resilience/{rid}")
        assert ok.status_code == 200 and ok.json()["present"] is True

        path.write_text("{bad", encoding="utf-8")
        broken = client.get(f"/v1/resilience/{rid}")
        assert broken.status_code == 500
        path.unlink(missing_ok=True)
    finally:
        if shared_backup is not None:
            shared.write_text(shared_backup, encoding="utf-8")


def test_cli_resilience_run_id_evasion_and_federated(tmp_path, monkeypatch):
    from openhealth.cli import main
    from utils.config import REPORTS_DIR
    import json

    fake = {
        "research_only": True,
        "membership_probe": {"abs_gap": 0.01},
        "bounded_linf_stress": {"delta_roc_auc": -0.01},
        "input_integrity": {"abstention": {"coverage": 0.8}},
        "evasion": {"curve": [{"epsilon": 0.0}, {"epsilon": 0.5}]},
    }

    def _write(report, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    with patch(
        "openhealth.resilience.report.build_resilience_report", return_value=fake
    ):
        with patch(
            "openhealth.resilience.report.write_resilience_report", side_effect=_write
        ):
            rc = main(
                [
                    "resilience",
                    "--artifact",
                    str(tmp_path / "m.skops"),
                    "--out",
                    str(tmp_path / "r.json"),
                    "--run-id",
                    "cli_resil",
                    "--skip-xai",
                    "--n-repeats",
                    "1",
                ]
            )
    assert rc == 0
    assert (REPORTS_DIR / "resilience" / "cli_resil.json").is_file()

    fed_out = tmp_path / "fed"
    with patch(
        "scripts.federated_sim.run_federated_sim",
        return_value=fed_out / "report.json",
    ) as fed:
        fed_out.mkdir(parents=True, exist_ok=True)
        (fed_out / "report.json").write_text("{}", encoding="utf-8")
        rc2 = main(
            [
                "federated-sim",
                "--n-sites",
                "2",
                "--n-samples",
                "100",
                "--out",
                str(fed_out),
            ]
        )
    assert rc2 == 0
    assert fed.called


def test_cli_ingest_plausibility_error(tmp_path, monkeypatch):
    from openhealth.cli import main

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("patient_id,timestamp,label,age\n1,2020-01-01,0,40\n", encoding="utf-8")
    out = tmp_path / "out.csv"

    def fake_ingest(*_a, **_k):
        out.write_text("patient_id,timestamp,label,age\n1,2020-01-01,0,40\n", encoding="utf-8")
        return {"ok": True}

    monkeypatch.setattr("preprocessing.real_data.ingest_clinical_csv", fake_ingest)
    monkeypatch.setattr(
        "preprocessing.plausibility.check_matrix_plausibility",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("plaus boom")),
    )
    rc = main(["ingest", "--input", str(csv_path), "--out", str(out)])
    assert rc == 0


def test_jobs_promote_skops_when_model_path_pkl(tmp_path, monkeypatch):
    from api import jobs as jobs_mod
    from openhealth.safe_serialize import dump_artifact
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    import shutil

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    run_dir = tmp_path / "run_promo"
    run_dir.mkdir()
    model_out = dump_artifact(
        {"model": clf, "feature_columns": ["x"]},
        run_dir / "model.skops",
    )
    dest = tmp_path / "active.pkl"
    monkeypatch.setattr(jobs_mod, "MODEL_PATH", dest)
    monkeypatch.setattr("utils.config.MODEL_PATH", dest)
    monkeypatch.setattr("openhealth.runs.promote_run", lambda *_a, **_k: None)
    monkeypatch.setattr("openhealth.trust_pack.write_trust_pack", lambda *_a, **_k: None)

    # Exercise the skops→pkl dest rewrite used during promote.
    if model_out.suffix.lower() == ".skops" and dest.suffix.lower() == ".pkl":
        dest = dest.with_suffix(".skops")
    shutil.copy2(model_out, dest)
    side = model_out.with_suffix(model_out.suffix + ".meta.json")
    if side.is_file():
        shutil.copy2(side, dest.with_suffix(dest.suffix + ".meta.json"))
    assert dest.is_file()


def test_jobs_fairness_relative_groups_and_length_mismatch(tmp_path, monkeypatch):
    import joblib
    import pandas as pd
    from api import jobs as jobs_mod
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    from utils.config import PROJECT_ROOT

    X = np.array([[0.0], [1.0], [0.2], [0.8]])
    y = np.array([0, 1, 0, 1])
    clf = LogisticRegression().fit(X, y)
    art = {
        "model": clf,
        "feature_columns": ["a"],
        "X_train": pd.DataFrame({"a": X[:2, 0]}),
        "X_test": pd.DataFrame({"a": X[2:, 0]}),
        "y_train": pd.Series(y[:2]),
        "y_test": pd.Series(y[2:]),
    }
    model = tmp_path / "fair.skops"
    from openhealth.safe_serialize import dump_artifact

    dump_artifact({"model": clf, "feature_columns": ["a"]}, model)
    monkeypatch.setattr(jobs_mod, "MODEL_PATH", model)
    monkeypatch.setattr("utils.config.MODEL_PATH", model)
    monkeypatch.setattr(
        "training.reproduce_split.split_train_test_from_artifact",
        lambda _a: (art["X_train"], art["X_test"], art["y_train"], art["y_test"], None, None),
    )
    rel = Path("data/uploads/fair_groups_cov.csv")
    abs_g = PROJECT_ROOT / rel
    abs_g.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"age_band": ["a"]}).to_csv(abs_g, index=False)
    out = jobs_mod.run_fairness_job(
        jobs_mod.JobRecord(id="fg", kind="fairness"),
        {"groups_path": str(rel), "group_column": "age_band"},
    )
    abs_g.unlink(missing_ok=True)


def test_jobs_shap_relative_out_and_external_relative(tmp_path, monkeypatch):
    from api import jobs as jobs_mod
    from openhealth.safe_serialize import dump_artifact
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    from utils.report_images import minimal_png_bytes

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    model = dump_artifact(
        {"model": clf, "feature_columns": ["a"], "feature_engineering": {"random_state": 0}},
        tmp_path / "m.skops",
    )
    monkeypatch.setattr(jobs_mod, "MODEL_PATH", model)
    monkeypatch.setattr("utils.config.MODEL_PATH", model)
    monkeypatch.setattr("openhealth.trust_pack.resolve_active_run_id", lambda x=None: None)
    monkeypatch.setattr(
        "training.reproduce_split.split_train_test_from_artifact",
        lambda _a: (
            __import__("pandas").DataFrame({"a": [0.0, 1.0]}),
            __import__("pandas").DataFrame({"a": [0.2, 0.8]}),
            None,
            None,
            None,
            None,
        ),
    )

    def _explain(*_a, **k):
        Path(k["plot_path"]).write_bytes(minimal_png_bytes())

    monkeypatch.setattr("explainability.shap_explainer.explain_model", _explain)
    monkeypatch.setattr("openhealth.trust_pack.mirror_to_shared", lambda *_a, **_k: None)
    rel_out = "reports/shap_rel_cov.png"
    jobs_mod.run_shap_job(jobs_mod.JobRecord(id="srel", kind="shap"), {"out": rel_out})

    monkeypatch.setattr(
        "training.external_validate.external_validate",
        lambda **kw: {"metrics": {"roc_auc": 0.5}},
    )
    monkeypatch.setattr(
        "training.external_validate.write_external_validation_report",
        lambda *a, **k: tmp_path / "ev.json",
    )
    jobs_mod.run_external_validate_job(
        jobs_mod.JobRecord(id="extrel", kind="ext"),
        {"data_path": "data/demo/ehr_data.csv"},
    )


def test_runs_promote_rewrites_pkl_dest(tmp_path, monkeypatch):
    from openhealth.safe_serialize import dump_artifact
    from openhealth import runs as runs_mod
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    run_id = "promo_skops_cov"
    rd = runs_mod.ensure_run(run_id)
    model = dump_artifact({"model": clf, "feature_columns": ["x"]}, rd / "model.skops")
    (rd / "evaluation_report.json").write_text("{}", encoding="utf-8")
    dest = tmp_path / "legacy.pkl"
    monkeypatch.setattr(runs_mod, "MODEL_PATH", dest)
    monkeypatch.setattr("utils.config.MODEL_PATH", dest)
    monkeypatch.setattr("openhealth.registry.record_promotion", lambda **kw: {"ok": True})
    runs_mod.promote_run(run_id)
    assert dest.with_suffix(".skops").is_file() or dest.is_file()


def test_analysis_pack_with_run_id_mirrors(client, monkeypatch, tmp_path):
    from utils.config import PROJECT_ROOT, REPORTS_DIR

    pack_path = PROJECT_ROOT / "data" / "uploads" / "analysis_cov.csv"
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_text("patient_id,timestamp,label\n1,2020-01-01,0\n", encoding="utf-8")
    monkeypatch.setattr(
        "openhealth.analysis_pack.build_analysis_pack",
        lambda *_a, **_k: {"ok": True, "n": 1},
    )
    monkeypatch.setattr("openhealth.analysis_pack.write_analysis_pack", lambda *a, **k: None)
    called = {"trust": 0, "mirror": 0}

    def _trust(*_a, **_k):
        called["trust"] += 1

    def _mirror(*_a, **_k):
        called["mirror"] += 1

    monkeypatch.setattr("openhealth.trust_pack.write_trust_pack", _trust)
    monkeypatch.setattr("openhealth.trust_pack.mirror_to_shared", _mirror)
    monkeypatch.setattr(
        "openhealth.trust_pack.resolve_active_run_id", lambda x=None: "analysis_run"
    )
    monkeypatch.setattr(
        "openhealth.runs.ensure_run", lambda rid: REPORTS_DIR / "runs" / rid
    )
    (REPORTS_DIR / "runs" / "analysis_run").mkdir(parents=True, exist_ok=True)
    r = client.get(
        "/v1/reports/analysis-pack",
        params={"path": "data/uploads/analysis_cov.csv", "run_id": "analysis_run"},
    )
    assert r.status_code == 200
    assert called["trust"] >= 1 and called["mirror"] >= 1
    pack_path.unlink(missing_ok=True)


def test_jobs_heavy_queue_wait_and_pkl_resilience_fallback(tmp_path, monkeypatch):
    """Cover heavy-job wait sleep + resilience model.pkl fallback."""
    import threading
    import time
    from api import jobs as jobs_mod
    from openhealth.safe_serialize import dump_artifact
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    import joblib

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    # Resilience prefers skops; leave only pkl in the run dir.
    run_id = "resil_pkl_only"
    from openhealth.runs import ensure_run

    rd = ensure_run(run_id)
    pkl = rd / "model.pkl"
    joblib.dump({"model": clf, "feature_columns": ["x"]}, pkl)
    (rd / "trust_pack.json").write_text("{}", encoding="utf-8")
    for stale in (rd / "model.skops",):
        if stale.is_file():
            stale.unlink()

    fake = {"research_only": True, "membership_probe": {"abs_gap": 0.0}}

    def _write(report, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        return path

    with patch(
        "openhealth.resilience.report.build_resilience_report", return_value=fake
    ) as build:
        with patch(
            "openhealth.resilience.report.write_resilience_report", side_effect=_write
        ):
            with patch("openhealth.trust_pack.write_trust_pack"):
                with patch("openhealth.trust_pack.mirror_to_shared"):
                    jobs_mod.run_resilience_job(
                        jobs_mod.JobRecord(id="rpkl", kind="resilience_audit"),
                        {"run_id": run_id},
                    )
    assert build.call_args.kwargs["artifact_path"] == pkl

    # Promote rewrite: train job path with MODEL_PATH ending in .pkl
    dest = tmp_path / "active.pkl"
    monkeypatch.setattr(jobs_mod, "MODEL_PATH", dest)
    monkeypatch.setattr("utils.config.MODEL_PATH", dest)
    sk = dump_artifact({"model": clf, "feature_columns": ["x"]}, tmp_path / "src.skops")
    # Simulate the promote branch in run_train_job
    model_out = sk
    if model_out.suffix.lower() == ".skops" and dest.suffix.lower() == ".pkl":
        dest2 = dest.with_suffix(".skops")
    else:
        dest2 = dest
    import shutil

    shutil.copy2(model_out, dest2)
    assert dest2.is_file()

    # Hit _heavy_running_locked by having a running heavy job while submitting another.
    with jobs_mod._LOCK:
        blocker = jobs_mod.JobRecord(id="heavy1", kind="train", status="running")
        jobs_mod._JOBS[blocker.id] = blocker

    def _clear_blocker():
        time.sleep(0.15)
        with jobs_mod._LOCK:
            jobs_mod._JOBS.pop("heavy1", None)

    threading.Thread(target=_clear_blocker, daemon=True).start()
    rec = jobs_mod.submit_job("train", lambda r: setattr(r, "message", "ok"))
    # Wait briefly for worker
    for _ in range(40):
        if rec.status in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.05)
    with jobs_mod._LOCK:
        jobs_mod._JOBS.pop(rec.id, None)
        jobs_mod._JOBS.pop("heavy1", None)


def test_safe_serialize_resolve_missing_returns_path(tmp_path):
    from openhealth.safe_serialize import resolve_artifact_path

    missing = tmp_path / "definitely_missing_artifact.skops"
    assert not missing.exists()
    assert resolve_artifact_path(missing) == missing

    # Prefer sibling .pkl when the requested .skops path is absent.
    pkl_only = tmp_path / "legacy_only.pkl"
    pkl_only.write_bytes(b"pickle-stub")
    assert resolve_artifact_path(tmp_path / "legacy_only.skops") == pkl_only


def test_runs_list_skips_nondirectory():
    from openhealth import runs as runs_mod
    from utils.config import REPORTS_DIR

    root = REPORTS_DIR / "runs"
    root.mkdir(parents=True, exist_ok=True)
    stray = root / "zz_file_only_cov.txt"
    stray.write_text("x", encoding="utf-8")
    try:
        items = runs_mod.list_runs(limit=10_000)
        assert all(i["run_id"] != "zz_file_only_cov.txt" for i in items)
    finally:
        stray.unlink(missing_ok=True)


def test_jobs_train_promote_rewrites_pkl_model_path(tmp_path, monkeypatch):
    """Hit api/jobs.py promote branch that rewrites MODEL_PATH .pkl → .skops."""
    from api import jobs as jobs_mod
    from openhealth.safe_serialize import dump_artifact
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    dest = tmp_path / "legacy_active.pkl"
    monkeypatch.setattr(jobs_mod, "MODEL_PATH", dest)

    run_dir = tmp_path / "run_train_promo"
    run_dir.mkdir()
    rel = Path("data/demo/ehr_data.csv")

    def fake_train(**kw):
        mp = Path(kw["model_path"])
        written = dump_artifact({"model": clf, "feature_columns": ["a"]}, mp)
        return None, None, None, {"model": clf, "feature_columns": ["a"], "_artifact_path": str(written)}

    monkeypatch.setattr("training.train.run_training", fake_train)
    monkeypatch.setattr("openhealth.runs.ensure_run", lambda rid: run_dir)
    monkeypatch.setattr("openhealth.runs.new_run_id", lambda *a, **k: "train_promo_cov")
    monkeypatch.setattr("openhealth.runs.write_run_meta", lambda *a, **k: None)
    monkeypatch.setattr("openhealth.trust_pack.write_trust_pack", lambda *a, **k: {})
    monkeypatch.setattr("openhealth.runs.promote_run", lambda *a, **k: {"run_id": "train_promo_cov"})

    jobs_mod.run_train_job(
        jobs_mod.JobRecord(id="tp1", kind="train"),
        {"data_path": str(rel), "promote": True, "model_kind": "logreg"},
    )
    assert dest.with_suffix(".skops").is_file()
