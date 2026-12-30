"""End-to-end light benchmark on a tiny cohort (no network)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from preprocessing.data_source import DataSourceError
from training.benchmark import load_benchmark_config, run_benchmark
from training.eval_plots import save_leaderboard_plot, save_roc_curve_plot


def _tiny_longitudinal(path: Path, n_patients: int = 20) -> Path:
    rows = []
    for pid in range(1, n_patients + 1):
        for i, day in enumerate(("2023-01-01", "2023-03-01", "2023-06-01")):
            rows.append(
                {
                    "patient_id": pid,
                    "timestamp": day,
                    "glucose": 90 + pid * 3 + i,
                    "blood_pressure": 110 + pid,
                    "cholesterol": 180 + pid,
                    "age": 35 + pid,
                    "sex": pid % 2,
                    "label": 1 if pid > n_patients // 2 else 0,
                }
            )
    path.write_text(pd.DataFrame(rows).to_csv(index=False), encoding="utf-8")
    return path


def test_load_default_benchmark_config():
    cfg = load_benchmark_config("config/benchmark.yaml")
    assert cfg["version"] == 1
    assert "logreg" in cfg["models"]


def test_load_benchmark_config_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_benchmark_config(tmp_path / "nope.yaml")


def test_light_benchmark_writes_artifacts(tmp_path: Path):
    data = _tiny_longitudinal(tmp_path / "cohort.csv")
    cfg = tmp_path / "bench.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "run": {"seed": 0, "name": "unit"},
                "data": {
                    "mode": "synthetic",
                    "source_type": "synthetic",
                    "path": str(data),
                    "format": "longitudinal",
                },
                "models": ["logreg"],
                "features": {"windows_days": [30, 180], "window_days": 180},
                "split": {"by_patient": True, "temporal": False, "test_size": 0.25, "val_size": 0.0},
                "training": {"calibrate": False},
                "evaluation": {"threshold": 0.5, "ece_bins": 5},
                "bootstrap": {"enabled": True, "n_boot": 20},
                "fairness": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "artifacts"
    summary = run_benchmark(
        config_path=cfg,
        data_path=data,
        mode="synthetic",
        models=["logreg"],
        seed=0,
        out_dir=out,
        light=True,
        download=False,
    )
    assert summary["selected_model"] == "logreg"
    assert (out / "leaderboard.csv").is_file()
    assert (out / "summary.json").is_file()
    assert (out / "eval_logreg.json").is_file()
    assert (out / "plots" / "roc_logreg.png").is_file()
    assert summary["data"]["is_synthetic"] is True
    board = summary["leaderboard"]
    assert board[0]["model"] == "logreg"
    assert "specificity" in board[0]
    assert "cm_tp" in board[0]


def test_benchmark_real_mode_without_data_fails():
    with pytest.raises(DataSourceError, match="Real EHR data"):
        run_benchmark(config_path="config/benchmark.yaml", mode="real", download=False)


def test_benchmark_real_mode_overrides_synthetic_config_source(tmp_path: Path):
    csv_path = _tiny_longitudinal(tmp_path / "hospital.csv")
    out = tmp_path / "bench_real"
    summary = run_benchmark(
        config_path="config/benchmark.yaml",
        data_path=str(csv_path),
        mode="real",
        models=["logreg"],
        light=True,
        out_dir=out,
        download=False,
    )
    assert summary["data"]["is_real"] is True
    assert summary["data"]["source_type"] == "byo"
    assert (out / "summary.json").is_file()


def test_eval_plot_helpers(tmp_path: Path):
    y = [0, 0, 1, 1, 0, 1]
    p = [0.1, 0.2, 0.8, 0.7, 0.3, 0.9]
    roc = save_roc_curve_plot(y, p, tmp_path / "roc.png")
    assert roc.is_file()
    board = save_leaderboard_plot(
        [{"model": "logreg", "roc_auc": 0.8}, {"model": "rf", "roc_auc": 0.7}],
        tmp_path / "lb.png",
    )
    assert board.is_file()
