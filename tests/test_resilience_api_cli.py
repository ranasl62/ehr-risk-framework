"""API + CLI coverage for resilience audit feature."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from utils.config import MODEL_PATH, REPORTS_DIR


@pytest.fixture()
def client():
    from api.main import app

    return TestClient(app)


@pytest.fixture()
def ensure_model(tmp_path):
    """Ensure MODEL_PATH (or sibling .skops) exists for job entry checks."""
    from openhealth.safe_serialize import dump_artifact, resolve_artifact_path
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    resolved = resolve_artifact_path(MODEL_PATH)
    if resolved.is_file():
        yield resolved
        return
    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    Path(MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    out = dump_artifact(
        {"model": clf, "feature_columns": ["x"]},
        Path(MODEL_PATH).with_suffix(".skops"),
    )
    yield out


def test_resilience_report_absent(client):
    path = REPORTS_DIR / "resilience_report.json"
    if path.is_file():
        path.unlink()
    r = client.get("/v1/reports/resilience")
    assert r.status_code == 200
    assert r.json().get("present") is False


def test_resilience_job_409_busy(client, monkeypatch):
    def _busy(*_a, **_k):
        raise RuntimeError("busy")

    monkeypatch.setattr("api.framework_routes.submit_job", _busy)
    r = client.post("/v1/jobs/resilience-audit", json={})
    assert r.status_code == 409


def test_run_resilience_job_writes_report(ensure_model):
    from api.jobs import JobRecord, run_resilience_job

    fake = {
        "research_only": True,
        "not_a_security_product": True,
        "membership_probe": {"abs_gap": 0.01},
        "tabular_stress": {"baseline": {"roc_auc": 0.7}},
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
            with patch("openhealth.trust_pack.write_trust_pack"):
                with patch("openhealth.trust_pack.mirror_to_shared"):
                    rec = JobRecord(id="t1", kind="resilience_audit")
                    run_resilience_job(rec, {})
    assert "resilience" in rec.message


def test_run_resilience_job_missing_model(monkeypatch, tmp_path: Path):
    from api.jobs import JobRecord, run_resilience_job

    monkeypatch.setattr("api.jobs.MODEL_PATH", str(tmp_path / "absent.pkl"))
    with pytest.raises(FileNotFoundError, match="train first"):
        run_resilience_job(JobRecord(id="t0", kind="resilience_audit"), {})


def test_run_resilience_job_with_run_id(ensure_model, tmp_path: Path, monkeypatch):
    from api.jobs import JobRecord, run_resilience_job
    from openhealth.runs import ensure_run, run_path
    from openhealth.safe_serialize import dump_artifact
    import shutil

    run_id = "resil_unit_run"
    rd = ensure_run(run_id)
    src = Path(MODEL_PATH)
    if not src.is_file():
        from openhealth.safe_serialize import resolve_artifact_path

        src = resolve_artifact_path(MODEL_PATH)
    dest_name = "model.skops" if src.suffix.lower() == ".skops" else "model.pkl"
    shutil.copy2(src, rd / dest_name)
    side = src.with_suffix(src.suffix + ".meta.json")
    if side.is_file():
        shutil.copy2(side, rd / f"{dest_name}.meta.json")
    (rd / "trust_pack.json").write_text(json.dumps({"artifacts": {}}), encoding="utf-8")

    fake = {"research_only": True, "membership_probe": {"abs_gap": 0.0}}

    def _write(report, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    with patch(
        "openhealth.resilience.report.build_resilience_report", return_value=fake
    ) as build:
        with patch(
            "openhealth.resilience.report.write_resilience_report", side_effect=_write
        ):
            with patch("openhealth.trust_pack.write_trust_pack") as wtp:
                with patch("openhealth.trust_pack.mirror_to_shared") as mirror:
                    rec = JobRecord(id="t2", kind="resilience_audit")
                    run_resilience_job(rec, {"run_id": run_id, "n_repeats": 1})
    assert build.call_args.kwargs["artifact_path"] == rd / dest_name
    assert build.call_args.kwargs["trust_pack_path"] == rd / "trust_pack.json"
    assert wtp.called
    assert mirror.call_count >= 2
    assert (REPORTS_DIR / "resilience_report.json").is_file()
    assert (run_path(run_id) / "resilience_report.json").is_file()


def test_resilience_report_present(client, ensure_model):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "resilience_report.json").write_text(
        json.dumps({"research_only": True, "ok": True}), encoding="utf-8"
    )
    r = client.get("/v1/reports/resilience")
    assert r.status_code == 200
    assert r.json().get("present") is True


def test_resilience_report_invalid_json(client):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / "resilience_report.json"
    path.write_text("{not-json", encoding="utf-8")
    r = client.get("/v1/reports/resilience")
    assert r.status_code == 500


def test_start_resilience_route_queues(client):
    called = {}

    def _submit(kind, fn):
        from api.jobs import JobRecord

        called["kind"] = kind
        return JobRecord(id="rid", kind=kind, status="queued")

    with patch("api.framework_routes.submit_job", side_effect=_submit):
        r = client.post("/v1/jobs/resilience-audit", json={"n_repeats": 2})
    assert r.status_code == 200
    assert called["kind"] == "resilience_audit"


def test_cli_resilience(tmp_path: Path):
    from openhealth.cli import main

    fake = {"research_only": True, "membership_probe": {"abs_gap": 0.02}}
    out = tmp_path / "out.json"

    def _write(report, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(report), encoding="utf-8")
        return Path(path)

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
                    str(tmp_path / "m.pkl"),
                    "--out",
                    str(out),
                    "--n-repeats",
                    "1",
                ]
            )
            rc2 = main(
                [
                    "resilience",
                    "--artifact",
                    str(tmp_path / "m.pkl"),
                    "--out",
                    "reports/cli_resilience_rel.json",
                    "--n-repeats",
                    "1",
                ]
            )
    assert rc == 0 and rc2 == 0
    assert out.is_file()
    assert (REPORTS_DIR / "cli_resilience_rel.json").is_file() or (
        Path("reports/cli_resilience_rel.json").is_file()
    )


def test_safe_serialize_warn_true(tmp_path: Path):
    from openhealth.safe_serialize import dump_artifact, load_artifact_checked
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    clf = LogisticRegression().fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    path = tmp_path / "w.pkl"
    dump_artifact(
        {"model": clf, "feature_columns": ["a"]},
        path,
        allow_unsafe_pickle=True,
        prefer_skops=False,
    )
    with pytest.warns(UserWarning, match="pickle"):
        load_artifact_checked(path, warn=True, allow_unsafe_pickle=True)


def test_mirror_to_shared_early_returns(tmp_path: Path):
    from openhealth.trust_pack import mirror_to_shared

    mirror_to_shared(tmp_path / "missing.txt", "x.txt")
    stub = tmp_path / "bad.png"
    stub.write_bytes(b"not-a-png")
    with patch("openhealth.trust_pack.is_valid_report_png", return_value=False):
        mirror_to_shared(stub, "bad.png")


def test_shap_job_removes_invalid_stubs(ensure_model, tmp_path: Path, monkeypatch):
    """Hit run_shap_job branches that drop magic-only / corrupt PNG stubs."""
    from api.jobs import JobRecord, run_shap_job
    from openhealth import trust_pack
    from utils.report_images import minimal_png_bytes

    shared = REPORTS_DIR / "shap_summary.png"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    shared.write_bytes(b"\x89PNG\r\n\x1a\n")  # invalid stub
    custom = tmp_path / "shap_out.png"
    custom.write_bytes(b"\x89PNG\r\n\x1a\n")

    def _explain(*_a, **k):
        plot_path = Path(k["plot_path"])
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_path.write_bytes(minimal_png_bytes())

    monkeypatch.setattr("explainability.shap_explainer.explain_model", _explain)
    monkeypatch.setattr("openhealth.trust_pack.resolve_active_run_id", lambda x=None: None)
    monkeypatch.setattr(
        "training.reproduce_split.split_train_test_from_artifact",
        lambda _a: (
            __import__("numpy").zeros((4, 1)),
            __import__("numpy").zeros((2, 1)),
            __import__("numpy").array([0, 1, 0, 1]),
            __import__("numpy").array([0, 1]),
            None,
            None,
        ),
    )
    # First: invalid `out` stub removed before write
    run_shap_job(
        JobRecord(id="shap_stub", kind="shap"),
        {"out": str(custom)},
    )
    assert custom.is_file() and custom.stat().st_size >= 64

    # Leave shared corrupt; skip the mid-job remirror so cleanup lines 550-552 run.
    shared.write_bytes(b"\x89PNG\r\n\x1a\n")
    real_mirror = trust_pack.mirror_to_shared
    calls = {"n": 0}

    def _mirror_once(src, name):
        calls["n"] += 1
        if calls["n"] == 1:
            return
        return real_mirror(src, name)

    monkeypatch.setattr("openhealth.trust_pack.mirror_to_shared", _mirror_once)
    run_shap_job(
        JobRecord(id="shap_stub2", kind="shap"),
        {"out": str(custom)},
    )
    assert shared.is_file() and shared.stat().st_size >= 64
    assert calls["n"] >= 2
