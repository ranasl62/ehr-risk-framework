"""API startup recovery when the demo model artifact is missing."""

from __future__ import annotations

import subprocess
from pathlib import Path

from api import demo_model


def test_auto_train_enabled_default_and_disabled(monkeypatch):
    monkeypatch.delenv("EHR_AUTO_TRAIN_DEMO", raising=False)
    assert demo_model.auto_train_enabled() is True
    monkeypatch.setenv("EHR_AUTO_TRAIN_DEMO", "0")
    assert demo_model.auto_train_enabled() is False
    monkeypatch.setenv("EHR_AUTO_TRAIN_DEMO", "OFF")
    assert demo_model.auto_train_enabled() is False


def test_model_file_ready(tmp_path):
    missing = tmp_path / "missing.pkl"
    assert demo_model.model_file_ready(missing) is False
    empty = tmp_path / "empty.pkl"
    empty.write_bytes(b"")
    assert demo_model.model_file_ready(empty) is False
    ready = tmp_path / "ready.pkl"
    ready.write_bytes(b"artifact")
    assert demo_model.model_file_ready(ready) is True


def test_demo_csv_path_prefers_raw_then_demo(monkeypatch, tmp_path):
    monkeypatch.setattr(demo_model, "PROJECT_ROOT", tmp_path)
    assert demo_model.demo_csv_path() is None
    demo_dir = tmp_path / "data" / "demo"
    demo_dir.mkdir(parents=True)
    demo_csv = demo_dir / "ehr_data.csv"
    demo_csv.write_text("patient_id\n1\n", encoding="utf-8")
    assert demo_model.demo_csv_path() == demo_csv
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_csv = raw_dir / "ehr_data.csv"
    raw_csv.write_text("patient_id\n1\n", encoding="utf-8")
    assert demo_model.demo_csv_path() == raw_csv


def test_ensure_demo_model_skips_when_present(monkeypatch, tmp_path):
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"present")
    monkeypatch.setattr(demo_model, "resolve_model_path", lambda: artifact)
    called = {"n": 0}

    def _boom(*_a, **_k):
        called["n"] += 1
        raise AssertionError("train should not run")

    monkeypatch.setattr(demo_model.subprocess, "run", _boom)
    assert demo_model.ensure_demo_model() is True
    assert called["n"] == 0


def test_ensure_demo_model_disabled(monkeypatch, tmp_path):
    artifact = tmp_path / "model.pkl"
    monkeypatch.setattr(demo_model, "resolve_model_path", lambda: artifact)
    monkeypatch.setenv("EHR_AUTO_TRAIN_DEMO", "0")
    assert demo_model.ensure_demo_model() is False


def test_ensure_demo_model_missing_csv(monkeypatch, tmp_path):
    artifact = tmp_path / "model.pkl"
    monkeypatch.setattr(demo_model, "resolve_model_path", lambda: artifact)
    monkeypatch.setenv("EHR_AUTO_TRAIN_DEMO", "1")
    monkeypatch.setattr(demo_model, "demo_csv_path", lambda: None)
    assert demo_model.ensure_demo_model() is False


def test_ensure_demo_model_train_failure(monkeypatch, tmp_path):
    artifact = tmp_path / "model.pkl"
    demo = tmp_path / "ehr_data.csv"
    demo.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(demo_model, "resolve_model_path", lambda: artifact)
    monkeypatch.setenv("EHR_AUTO_TRAIN_DEMO", "1")
    monkeypatch.setattr(demo_model, "demo_csv_path", lambda: demo)

    def _fail(*_a, **_k):
        raise subprocess.CalledProcessError(1, "train")

    monkeypatch.setattr(demo_model.subprocess, "run", _fail)
    assert demo_model.ensure_demo_model() is False


def test_ensure_demo_model_trains_when_missing(monkeypatch, tmp_path):
    artifact = tmp_path / "model.pkl"
    demo = tmp_path / "ehr_data.csv"
    demo.write_text("x\n", encoding="utf-8")
    monkeypatch.setattr(demo_model, "resolve_model_path", lambda: artifact)
    monkeypatch.setenv("EHR_AUTO_TRAIN_DEMO", "1")
    monkeypatch.setattr(demo_model, "demo_csv_path", lambda: demo)

    def _ok(cmd, cwd, check):
        assert check is True
        assert "--out" in cmd
        Path(cmd[cmd.index("--out") + 1]).write_bytes(b"trained")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(demo_model.subprocess, "run", _ok)
    assert demo_model.ensure_demo_model() is True
    assert artifact.read_bytes() == b"trained"


def test_lifespan_calls_ensure_demo_model(monkeypatch):
    seen = {"n": 0}

    def _ensure():
        seen["n"] += 1
        return True

    monkeypatch.setattr("api.demo_model.ensure_demo_model", _ensure)
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert seen["n"] == 1
