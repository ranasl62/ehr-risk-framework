"""Federated multi-site simulation sandbox."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.federated_sim import run_federated_sim


def test_federated_sim_report(tmp_path: Path):
    path = run_federated_sim(
        n_sites=3,
        n_samples=180,
        epsilon_dp=2.0,
        seed=0,
        out_dir=tmp_path,
    )
    assert path.is_file()
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["research_only"] is True
    assert body["n_sites"] == 3
    assert len(body["sites"]) >= 1
    assert "centralized" in body
    assert body["epsilon_dp"] == 2.0


def test_federated_sim_validation():
    with pytest.raises(ValueError):
        run_federated_sim(n_sites=1, n_samples=100)
    with pytest.raises(ValueError):
        run_federated_sim(n_sites=2, n_samples=10)
