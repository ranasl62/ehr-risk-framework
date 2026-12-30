"""Reproducible multi-model clinical ML benchmark (local artifacts, no MLOps platform)."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from fairness.bias_metrics import (
    binary_rates_by_group,
    demographic_parity_difference,
    subgroup_metrics_table,
)
from openhealth.compare import available_models
from preprocessing.data_source import (
    data_mode_banner,
    is_bundled_synthetic_path,
    require_source_honesty,
    resolve_data_source,
)
from preprocessing.real_data import load_clinical_frame, load_mimic_extract, missingness_report
from training.eval_plots import (
    save_calibration_curve_plot,
    save_confusion_matrix_plot,
    save_leaderboard_plot,
    save_pr_curve_plot,
    save_roc_curve_plot,
)
from training.evaluate import evaluate_binary
from training.reporting import save_json
from training.splits import (
    assert_no_group_leakage,
    group_train_val_test_indices,
    temporal_patient_train_val_test_indices,
    train_test_split_safe,
)
from training.train import fit_model, build_xy_longitudinal, build_xy_tabular, make_estimator
from models.calibration import calibrate_model
from utils.config import BENCHMARK_DIR, PROJECT_ROOT
from utils.json_safe import json_safe
from utils.logger import configure_logging, get_logger

log = get_logger("ehr_cd_risk.benchmark")

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "benchmark.yaml"

_METRIC_KEYS = (
    "roc_auc",
    "pr_auc",
    "auprc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "npv",
    "accuracy",
    "brier",
    "ece",
)


def _utc_run_id(seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_s{seed}"


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def load_benchmark_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Benchmark config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Benchmark config must be a mapping: {cfg_path}")
    raw["_config_path"] = _rel(cfg_path)
    return raw


def _cfg_get(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _limit_patients(df: pd.DataFrame, max_patients: int | None, seed: int) -> pd.DataFrame:
    if not max_patients or "patient_id" not in df.columns:
        return df
    pids = df["patient_id"].drop_duplicates()
    if len(pids) <= max_patients:
        return df
    keep = pids.sample(n=int(max_patients), random_state=seed)
    return df[df["patient_id"].isin(keep)].copy()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_frame(
    source,
    *,
    max_patients: int | None,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if source.source_type == "mimic" and source.mode == "real":
        df, meta = load_mimic_extract(source.path)
    else:
        df, meta = load_clinical_frame(
            source.path,
            data_format=source.data_format,
            source_type=source.source_type,
        )
    df = _limit_patients(df, max_patients, seed)
    meta["n_rows_used"] = int(len(df))
    meta["n_patients_used"] = int(df["patient_id"].nunique()) if "patient_id" in df.columns else int(len(df))
    meta["missingness"] = missingness_report(df)
    return df, meta


def _build_xy(df: pd.DataFrame, *, data_format: str, train_kwargs: dict[str, Any]):
    if data_format == "longitudinal":
        return build_xy_longitudinal(
            df,
            window_days=int(train_kwargs.get("window_days") or 180),
            label_col=train_kwargs.get("label_col"),
            windows_days=train_kwargs.get("windows_days"),
            horizon_days=train_kwargs.get("horizon_days"),
            index_strategy=str(train_kwargs.get("index_strategy") or "last_event"),
            index_time_col=train_kwargs.get("index_time_col"),
            feature_inclusive=bool(train_kwargs.get("feature_inclusive", True)),
        )
    return build_xy_tabular(df)


def _split_xy(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    df: pd.DataFrame,
    *,
    split_by_patient: bool,
    temporal_split: bool,
    val_size: float,
    test_size: float,
    seed: int,
    data_format: str,
):
    groups = np.asarray(groups)
    if temporal_split:
        if data_format != "longitudinal":
            raise ValueError("temporal_split requires longitudinal data.")
        from preprocessing.cleaning import clean_longitudinal_ehr

        last_e = clean_longitudinal_ehr(df).groupby("patient_id")["timestamp"].max()
        tr_i, va_i, te_i = temporal_patient_train_val_test_indices(
            groups, last_e, val_size=val_size, test_size=test_size
        )
        method = "temporal_patient_3way" if len(va_i) else "temporal_patient"
    elif split_by_patient:
        tr_i, va_i, te_i = group_train_val_test_indices(
            groups, y, val_size=val_size, test_size=test_size, random_state=seed
        )
        method = "patient_group_3way" if len(va_i) else "patient_group"
    else:
        X_tr, X_te, y_tr, y_te = train_test_split_safe(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        tr_i = X.index.get_indexer(X_tr.index)
        te_i = X.index.get_indexer(X_te.index)
        va_i = np.array([], dtype=int)
        method = "random_row"
        return X_tr, None, X_te, y_tr, None, y_te, method

    parts = [groups[tr_i], groups[te_i]]
    if len(va_i):
        parts.append(groups[va_i])
    assert_no_group_leakage(*parts)
    X_val = X.iloc[va_i] if len(va_i) else None
    y_val = y.iloc[va_i] if len(va_i) else None
    return X.iloc[tr_i], X_val, X.iloc[te_i], y.iloc[tr_i], y_val, y.iloc[te_i], method


def _age_band(values: np.ndarray) -> np.ndarray:
    out = []
    for v in values:
        if v != v:
            out.append("unknown")
        elif v < 50:
            out.append("<50")
        elif v < 65:
            out.append("50-64")
        else:
            out.append("65+")
    return np.asarray(out)


def _fairness_payload(X_test: pd.DataFrame, y_test, y_prob, y_pred, group_column: str | None) -> dict[str, Any] | None:
    col = None
    if group_column and group_column in X_test.columns:
        col = group_column
    else:
        for candidate in ("sex", "age"):
            if candidate in X_test.columns:
                col = candidate
                break
        if col is None:
            for c in X_test.columns:
                name = str(c).lower()
                if name.endswith("_sex") or name.endswith("_age") or name == "w180d_age":
                    col = c
                    break
    if col is None:
        return None
    series = pd.to_numeric(X_test[col], errors="coerce")
    if str(col).lower().endswith("age") or str(col).lower() == "age":
        group = _age_band(series.to_numpy())
        col_used = f"{col}_band"
    else:
        group = series.fillna(-1).to_numpy()
        col_used = str(col)
    if len(np.unique(group)) < 2:
        return {"group_column": col_used, "note": "fewer_than_two_groups"}
    y_t = np.asarray(y_test).astype(int)
    table = subgroup_metrics_table(y_t, y_pred, y_prob, group)
    rates = binary_rates_by_group(y_t, y_pred, group)
    dpd = demographic_parity_difference(y_pred, group)
    return {
        "group_column": col_used,
        "demographic_parity_difference": None if dpd != dpd else float(dpd),
        "subgroup_table": table.to_dict(orient="records"),
        "tpr_fpr_by_group": rates.to_dict(orient="records"),
    }


def _leaderboard_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in results:
        m = item.get("metrics") or {}
        row = {"model": item["model"], "selected": bool(item.get("selected"))}
        for k in _METRIC_KEYS:
            row[k] = m.get(k)
        cm = m.get("confusion_matrix") or {}
        row.update({f"cm_{k}": cm.get(k) for k in ("tn", "fp", "fn", "tp")})
        rows.append(row)
    return rows


def _write_leaderboard_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _score_auc(metrics: dict[str, Any]) -> float:
    auc = metrics.get("roc_auc")
    if auc is None or (isinstance(auc, float) and auc != auc):
        return -1.0
    return float(auc)


def run_benchmark(
    *,
    config_path: str | Path | None = None,
    data_path: str | Path | None = None,
    mode: str | None = None,
    models: list[str] | None = None,
    seed: int | None = None,
    out_dir: str | Path | None = None,
    light: bool = False,
    dataset: str | None = None,
    download: bool = True,
) -> dict[str, Any]:
    """
    Train each configured model on one leakage-safe split and persist a leaderboard.

    Synthetic/demo runs are labeled as software verification. Real mode fails
    closed if the path is missing or is a bundled fixture.
    """
    configure_logging()
    cfg = load_benchmark_config(config_path) if config_path or DEFAULT_CONFIG.is_file() else {}
    if not cfg and config_path:
        raise FileNotFoundError(config_path)

    run_seed = int(seed if seed is not None else _cfg_get(cfg, "run", "seed", default=42))
    np.random.seed(run_seed)

    data_cfg = cfg.get("data") or {}
    resolved_mode = mode or data_cfg.get("mode") or "synthetic"
    cfg_path = data_cfg.get("path")
    path_for_resolve = data_path
    if path_for_resolve is None:
        if resolved_mode == "real" and cfg_path and is_bundled_synthetic_path(cfg_path):
            path_for_resolve = None
        else:
            path_for_resolve = cfg_path
    source_type = data_cfg.get("source_type")
    # Default config is synthetic. CLI `--mode real` must not inherit that tag.
    if str(resolved_mode).strip().lower() == "real" and str(source_type or "").strip().lower() in {
        "synthetic",
        "demo",
        "",
    }:
        source_type = "byo"
    source = resolve_data_source(
        mode=resolved_mode,
        path=path_for_resolve,
        data_format=data_cfg.get("format"),
        source_type=source_type,
        public_dataset=dataset or data_cfg.get("public_dataset"),
        fallback_path=data_cfg.get("fallback_path"),
        download=download,
    )
    require_source_honesty(source)
    banner = data_mode_banner(source)
    log.info(banner)
    print(banner)

    max_patients = _cfg_get(cfg, "data", "max_patients", default=None)
    if light:
        max_patients = min(int(max_patients or 400), 400)
    df, load_meta = _prepare_frame(source, max_patients=max_patients, seed=run_seed)

    split_cfg = cfg.get("split") or {}
    split_by_patient = bool(split_cfg.get("by_patient", True))
    temporal_split = bool(split_cfg.get("temporal", False))
    test_size = float(split_cfg.get("test_size", 0.2))
    val_size = float(split_cfg.get("val_size", 0.1))
    if light:
        val_size = 0.0

    train_kwargs = {
        "window_days": _cfg_get(cfg, "features", "window_days", default=180),
        "windows_days": tuple(_cfg_get(cfg, "features", "windows_days", default=[7, 30, 180]) or [])
        if source.data_format == "longitudinal"
        else None,
        "horizon_days": _cfg_get(cfg, "features", "horizon_days", default=None),
        "index_strategy": _cfg_get(cfg, "features", "index_strategy", default="last_event"),
        "index_time_col": _cfg_get(cfg, "features", "index_time_col", default=None),
        "feature_inclusive": _cfg_get(cfg, "features", "feature_inclusive", default=True),
        "label_col": _cfg_get(cfg, "data", "label_col", default=None),
    }
    if source.data_format == "longitudinal" and not train_kwargs["windows_days"]:
        train_kwargs["windows_days"] = None

    X, y, feature_columns, groups = _build_xy(df, data_format=source.data_format, train_kwargs=train_kwargs)
    X_train, X_val, X_test, y_train, y_val, y_test, split_method = _split_xy(
        X,
        y,
        np.asarray(groups),
        df,
        split_by_patient=split_by_patient,
        temporal_split=temporal_split,
        val_size=val_size,
        test_size=test_size,
        seed=run_seed,
        data_format=source.data_format,
    )

    avail = available_models()
    kinds = list(models or _cfg_get(cfg, "models", default=None) or avail)
    if light:
        kinds = [k for k in kinds if k == "logreg"] or ["logreg"]
    kinds = [k for k in kinds if k in set(avail)]
    if not kinds:
        raise ValueError("No runnable models in benchmark config.")

    calibrate = bool(_cfg_get(cfg, "training", "calibrate", default=False))
    threshold = float(_cfg_get(cfg, "evaluation", "threshold", default=0.5))
    ece_bins = int(_cfg_get(cfg, "evaluation", "ece_bins", default=10))
    boot_cfg = cfg.get("bootstrap") or {}
    bootstrap = bool(boot_cfg.get("enabled", True))
    n_boot = int(boot_cfg.get("n_boot", 200))
    if light:
        n_boot = min(n_boot, 50)
    fairness_cfg = cfg.get("fairness") or {}
    do_fairness = bool(fairness_cfg.get("enabled", True))
    group_col = fairness_cfg.get("group_column")

    run_id = str(_cfg_get(cfg, "run", "name", default="") or _utc_run_id(run_seed))
    dest = Path(out_dir) if out_dir else (BENCHMARK_DIR / run_id)
    if not dest.is_absolute():
        dest = PROJECT_ROOT / dest
    dest.mkdir(parents=True, exist_ok=True)
    plots_dir = dest / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for kind in kinds:
        log.info("Training %s", kind)
        if calibrate:
            est = make_estimator(kind, y_for_imbalance=y_train)
            model = calibrate_model(est, X_train, y_train)
        else:
            model = fit_model(kind, X_train, y_train)
        metrics = evaluate_binary(
            model,
            X_test,
            y_test,
            threshold=threshold,
            ece_bins=ece_bins,
            include_curves=True,
            bootstrap_cis=bootstrap,
            n_boot=n_boot,
        )
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        save_calibration_curve_plot(y_test, y_prob, plots_dir / f"calibration_{kind}.png")
        save_roc_curve_plot(y_test, y_prob, plots_dir / f"roc_{kind}.png")
        save_pr_curve_plot(y_test, y_prob, plots_dir / f"pr_{kind}.png")
        save_confusion_matrix_plot(y_test, y_pred, plots_dir / f"confusion_{kind}.png")
        fairness = (
            _fairness_payload(X_test, y_test, y_prob, y_pred, group_col) if do_fairness else None
        )
        val_metrics = None
        if X_val is not None and y_val is not None and len(y_val):
            val_metrics = evaluate_binary(
                model,
                X_val,
                y_val,
                threshold=threshold,
                ece_bins=ece_bins,
                include_curves=False,
                bootstrap_cis=False,
            )
            val_metrics = {k: v for k, v in val_metrics.items() if k not in ("report", "curves", "bootstrap_cis")}
        row = {
            "model": kind,
            "calibrated": calibrate,
            "metrics": {k: v for k, v in metrics.items() if k not in ("report", "curves")},
            "curves": metrics.get("curves"),
            "bootstrap_cis": metrics.get("bootstrap_cis"),
            "fairness": fairness,
            "val_metrics": val_metrics,
            "selected": False,
        }
        save_json(dest / f"eval_{kind}.json", json_safe(row))
        results.append(row)

    results.sort(key=lambda r: _score_auc(r.get("metrics") or {}), reverse=True)
    if results:
        results[0]["selected"] = True
    board = _leaderboard_rows(results)
    _write_leaderboard_csv(board, dest / "leaderboard.csv")
    if board:
        save_leaderboard_plot(board, plots_dir / "leaderboard_auroc.png", metric="roc_auc")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "seed": run_seed,
        "config_path": cfg.get("_config_path"),
        "config_version": cfg.get("version"),
        "light": bool(light),
        "data": source.public_dict(),
        "data_sha256": _file_sha256(source.path),
        "load": load_meta,
        "split": {
            "method": split_method,
            "by_patient": split_by_patient,
            "temporal": temporal_split,
            "test_size": test_size,
            "val_size": val_size,
            "n_train": int(len(y_train)),
            "n_val": int(len(y_val)) if y_val is not None else 0,
            "n_test": int(len(y_test)),
            "n_features": int(len(feature_columns)),
        },
        "models": kinds,
        "ranking_metric": "roc_auc",
        "selected_model": results[0]["model"] if results else None,
        "leaderboard": board,
        "results": results,
        "banner": banner,
        "disclaimer": (
            "For research and education only. Outputs are not clinical recommendations "
            "and are not intended for patient care."
        ),
        "artifacts_dir": _rel(dest),
    }
    save_json(dest / "summary.json", json_safe(summary))
    save_json(dest / "config.resolved.json", json_safe({k: v for k, v in cfg.items() if k != "raw"}))
    latest = BENCHMARK_DIR / "latest.json"
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    latest.write_text(json.dumps(json_safe({"run_id": run_id, "path": _rel(dest)}), indent=2), encoding="utf-8")

    print(f"Benchmark artifacts → {dest}")
    print(f"{'model':<16} {'AUROC':>8} {'AUPRC':>8} {'F1':>8} {'Brier':>8} {'ECE':>8}")
    for row in board:
        def _fmt(key: str) -> str:
            v = row.get(key)
            if v is None or (isinstance(v, float) and v != v):
                return "n/a"
            return f"{float(v):.4f}"

        mark = "*" if row.get("selected") else " "
        print(
            f"{mark}{row['model']:<15} {_fmt('roc_auc'):>8} {_fmt('pr_auc'):>8} "
            f"{_fmt('f1'):>8} {_fmt('brier'):>8} {_fmt('ece'):>8}"
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    from preprocessing.data_source import DataSourceError

    p = argparse.ArgumentParser(description="Run the EHR risk model benchmark")
    p.add_argument("--config", default="config/benchmark.yaml")
    p.add_argument("--data", default=None)
    p.add_argument("--mode", default=None, choices=["synthetic", "real", "public", "demo"])
    p.add_argument("--dataset", default=None, help="Public dataset: uci_heart | pima_diabetes")
    p.add_argument("--models", default=None, help="Comma-separated model kinds")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--light", action="store_true", help="logreg only, smaller cohort, fewer bootstrap draws")
    p.add_argument("--no-download", action="store_true")
    args = p.parse_args(argv)
    kinds = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    try:
        run_benchmark(
            config_path=args.config,
            data_path=args.data,
            mode=args.mode,
            models=kinds,
            seed=args.seed,
            out_dir=args.out,
            light=args.light,
            dataset=args.dataset,
            download=not args.no_download,
        )
    except (DataSourceError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=__import__("sys").stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
