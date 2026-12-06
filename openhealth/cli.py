"""CLI: ehr-ai start | train | evaluate | benchmark | predict | ingest | explain | report | init"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from utils.config import PROJECT_ROOT, REPORTS_DIR


def _cmd_doctor(_: argparse.Namespace) -> int:
    from utils.config import MODEL_PATH

    ok = True
    print(f"Project root: {PROJECT_ROOT}")
    demo = PROJECT_ROOT / "data" / "raw" / "ehr_data.csv"
    synth = PROJECT_ROOT / "data" / "raw" / "paper_synthetic_cohort.csv"
    print(f"  demo CSV: {'OK' if demo.is_file() else 'MISSING'} ({demo})")
    print(f"  synthetic CSV: {'OK' if synth.is_file() else 'MISSING'}")
    print(f"  tasks/: {'OK' if (PROJECT_ROOT / 'tasks').is_dir() else 'MISSING'}")
    print(f"  LIMITATIONS.md: {'OK' if (PROJECT_ROOT / 'LIMITATIONS.md').is_file() else 'MISSING'}")
    from openhealth.safe_serialize import resolve_artifact_path

    _m = resolve_artifact_path(MODEL_PATH)
    print(f"  model artifact: {'present' if _m.is_file() else 'not trained yet'} ({_m.name})")
    docker = shutil.which("docker")
    print(f"  docker: {'OK' if docker else 'not found (native uvicorn path OK)'}")
    if not demo.is_file() and not synth.is_file():
        ok = False
    print("")
    print("Next: ehr-ai start   # or: docker compose up --build")
    print("UI → http://127.0.0.1:8080")
    return 0 if ok else 1


def _cmd_init(_: argparse.Namespace) -> int:
    uploads = PROJECT_ROOT / "data" / "uploads"
    uploads.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Workspace ready under {PROJECT_ROOT}")
    print("Next: ehr-ai start   # or: docker compose up --build")
    return 0


def _cmd_start(args: argparse.Namespace) -> int:
    compose = shutil.which("docker")
    if compose:
        cmd = ["docker", "compose", "up", "--build"]
        if args.detach:
            cmd.append("-d")
        print("Starting stack via docker compose…")
        print("UI → http://127.0.0.1:8080  API → http://127.0.0.1:8000/docs")
        return subprocess.call(cmd, cwd=str(PROJECT_ROOT))
    print(
        "Docker not found. Start locally:\n"
        "  PYTHONPATH=. uvicorn api.main:app --reload --port 8000\n"
        "  cd web && npm start\n"
        "Or install Docker Desktop and re-run: ehr-ai start",
        file=sys.stderr,
    )
    return 1


def _cmd_train(args: argparse.Namespace) -> int:
    from openhealth.api import train
    from openhealth.task_spec import load_task

    kwargs = {}
    data = args.data
    if args.task:
        spec = load_task(args.task)
        params = spec.to_train_params(data)
        data = params.pop("data_path")
        kwargs.update({k: v for k, v in params.items() if k != "task_id"})
        if kwargs.get("windows_days"):
            kwargs["windows_days"] = tuple(kwargs["windows_days"])
    if args.model:
        kwargs["model_kind"] = args.model
    if args.format:
        kwargs["data_format"] = args.format
    train(data_path=data, out=args.out, **kwargs)
    print("Training complete.")
    return 0


def _cmd_evaluate(_: argparse.Namespace) -> int:
    from openhealth.api import evaluate
    import json

    ev = evaluate()
    print(json.dumps(ev.get("metrics") or ev, indent=2, default=str))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    from openhealth.api import explain

    path = explain(out=args.out)
    print(f"SHAP written → {path}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from api.data_io import build_results_zip

    out = Path(args.out or (REPORTS_DIR / "ehr_risk_results_pack.zip"))
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build_results_zip())
    print(f"Results pack → {out}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from openhealth.compare import compare_models
    from openhealth.task_spec import load_task

    kwargs: dict = {"data_path": args.data, "calibrate": args.calibrate}
    if args.task:
        spec = load_task(args.task)
        params = spec.to_train_params(args.data)
        kwargs["data_path"] = params["data_path"]
        kwargs.update(
            {
                "data_format": params["data_format"],
                "windows_days": params.get("windows_days"),
                "window_days": params.get("window_days", 180),
                "horizon_days": params.get("horizon_days"),
                "index_strategy": params.get("index_strategy", "last_event"),
                "index_time_col": params.get("index_time_col"),
                "feature_inclusive": params.get("feature_inclusive", True),
                "label_col": params.get("label_col"),
                "split_by_patient": params.get("split_by_patient", True),
                "temporal_split": params.get("temporal_split", False),
                "calibrate": params.get("calibrate", args.calibrate),
            }
        )
    summary = compare_models(**kwargs)
    print(f"Selected: {summary.get('selected_model')}")
    for row in summary.get("comparison") or []:
        mark = "*" if row.get("selected") else " "
        print(f" {mark} {row['model']}: ROC-AUC={row.get('roc_auc')}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from preprocessing.data_source import DataSourceError
    from training.benchmark import run_benchmark

    kinds = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    try:
        summary = run_benchmark(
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
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Selected: {summary.get('selected_model')}")
    print(f"Artifacts: {summary.get('artifacts_dir')}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    import json

    from inference.predict import load_artifact, predict_row

    features: dict = {}
    try:
        if args.json:
            p = Path(args.json)
            raw = p.read_text(encoding="utf-8") if p.is_file() else args.json
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                print("JSON payload must be an object of feature → number", file=sys.stderr)
                return 1
            features.update(loaded)
        for item in args.feature or []:
            if "=" not in item:
                print("Each --feature must be KEY=VALUE", file=sys.stderr)
                return 1
            key, value = item.split("=", 1)
            if not key.strip():
                print("Each --feature must be KEY=VALUE", file=sys.stderr)
                return 1
            features[key.strip()] = float(value)
        if not features:
            print("predict requires --json and/or --feature KEY=VALUE", file=sys.stderr)
            return 1
        out = predict_row(features, load_artifact(args.artifact))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    import json

    import pandas as pd

    from preprocessing.data_source import DataSourceError
    from preprocessing.plausibility import check_matrix_plausibility
    from preprocessing.real_data import ingest_clinical_csv

    try:
        meta = ingest_clinical_csv(
            args.input,
            args.out,
            data_format=args.format,
            source_type=args.source_type,
        )
    except (DataSourceError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out_path = Path(args.out)
    if out_path.is_file():
        try:
            df = pd.read_csv(out_path, nrows=5000)
            numeric = df.select_dtypes(include="number")
            if len(numeric.columns) >= 1 and len(numeric) >= 1:
                plaus = check_matrix_plausibility(
                    numeric.to_numpy(dtype=float),
                    [str(c) for c in numeric.columns],
                )
                meta["plausibility"] = {
                    k: plaus[k]
                    for k in (
                        "ok",
                        "n_rows",
                        "n_rows_flagged",
                        "row_flag_rate",
                        "n_cells_flagged",
                    )
                }
        except Exception as exc:  # noqa: BLE001 — best-effort research check
            meta["plausibility_error"] = str(exc)
    print(json.dumps(meta, indent=2, default=str))
    return 0


def _cmd_resilience(args: argparse.Namespace) -> int:
    from openhealth.resilience.report import build_resilience_report, write_resilience_report
    from openhealth.safe_serialize import resolve_artifact_path
    from utils.config import MODEL_PATH

    artifact = resolve_artifact_path(args.artifact or MODEL_PATH)
    trust = Path(args.trust_pack) if args.trust_pack else (REPORTS_DIR / "trust_pack.json")
    report = build_resilience_report(
        artifact_path=artifact,
        trust_pack_path=trust if trust.is_file() else None,
        noise_std=args.noise_std,
        n_repeats=args.n_repeats,
        epsilon_z=args.epsilon_z,
        anomaly_contamination=args.anomaly_contamination,
        abstain_keep_frac=args.abstain_keep_frac,
        run_poisoning=not args.skip_poisoning,
        run_xai=not args.skip_xai,
        allow_unsafe_pickle=bool(args.allow_unsafe_pickle),
    )
    out = Path(args.out or (REPORTS_DIR / "resilience_report.json"))
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    write_resilience_report(report, out)
    if args.run_id:
        write_resilience_report(report, REPORTS_DIR / "resilience" / f"{args.run_id}.json")
    print(f"Resilience report (research-only) → {out}")
    gap = (report.get("membership_probe") or {}).get("abs_gap")
    print(f"  membership abs_gap={gap}")
    delta = (report.get("bounded_linf_stress") or {}).get("delta_roc_auc")
    cov = ((report.get("input_integrity") or {}).get("abstention") or {}).get("coverage")
    print(f"  bounded_linf delta_roc_auc={delta} abstain_coverage={cov}")
    if report.get("evasion"):
        print(f"  evasion curve points={len(report['evasion'].get('curve') or [])}")
    return 0


def _cmd_federated_sim(args: argparse.Namespace) -> int:
    from scripts.federated_sim import run_federated_sim

    out = run_federated_sim(
        n_sites=args.n_sites,
        n_samples=args.n_samples,
        epsilon_dp=args.epsilon_dp,
        seed=args.seed,
        out_dir=Path(args.out) if args.out else (REPORTS_DIR / "federated_sim"),
    )
    print(f"Federated sim report → {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="ehr-ai",
        description="OpenHealth EHR research CLI — train, compare, explain, start workbench",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="Create uploads/reports dirs")
    s.set_defaults(func=_cmd_init)

    s = sub.add_parser("doctor", help="Check demo data, Docker, LIMITATIONS")
    s.set_defaults(func=_cmd_doctor)

    s = sub.add_parser("start", help="Start Docker workbench (API + Angular)")
    s.add_argument("-d", "--detach", action="store_true")
    s.set_defaults(func=_cmd_start)

    s = sub.add_parser("train", help="Train a model (optional --task YAML)")
    s.add_argument("--task", help="Task id or path (e.g. diabetes or tasks/diabetes.yaml)")
    s.add_argument("--data", default=None, help="CSV path (overrides task suggested_path)")
    s.add_argument("--model", default=None)
    s.add_argument("--format", default=None, choices=["longitudinal", "tabular"])
    s.add_argument("--out", default=None)
    s.set_defaults(func=_cmd_train)

    s = sub.add_parser("evaluate", help="Print latest evaluation metrics")
    s.set_defaults(func=_cmd_evaluate)

    s = sub.add_parser("explain", help="Generate SHAP summary")
    s.add_argument("--out", default=None)
    s.set_defaults(func=_cmd_explain)

    s = sub.add_parser("report", help="Write downloadable results ZIP")
    s.add_argument("--out", default=None)
    s.set_defaults(func=_cmd_report)

    s = sub.add_parser("compare", help="Train classical models and rank by ROC-AUC")
    s.add_argument("--task", default=None)
    s.add_argument("--data", default="data/raw/ehr_data.csv")
    s.add_argument("--calibrate", action="store_true")
    s.set_defaults(func=_cmd_compare)

    s = sub.add_parser("benchmark", help="Reproducible multi-model benchmark with persisted artifacts")
    s.add_argument("--config", default="config/benchmark.yaml")
    s.add_argument("--data", default=None, help="CSV path (overrides config/env)")
    s.add_argument("--mode", default=None, choices=["synthetic", "real", "public", "demo"])
    s.add_argument("--dataset", default=None, help="When --mode public: uci_heart | pima_diabetes")
    s.add_argument("--models", default=None, help="Comma-separated kinds, e.g. logreg,xgboost")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--out", default=None, help="Artifacts directory")
    s.add_argument("--light", action="store_true", help="Faster smoke: logreg, smaller N, fewer bootstrap draws")
    s.add_argument("--no-download", action="store_true")
    s.set_defaults(func=_cmd_benchmark)

    s = sub.add_parser("predict", help="Score one row against a saved artifact")
    s.add_argument("--artifact", default=None, help="model.pkl path (default MODEL_PATH)")
    s.add_argument("--json", default=None, help="JSON object or path to a JSON file")
    s.add_argument("--feature", action="append", default=None, help="KEY=VALUE (repeatable)")
    s.set_defaults(func=_cmd_predict)

    s = sub.add_parser("ingest", help="Normalize a user CSV onto the training schema")
    s.add_argument("--input", required=True)
    s.add_argument("--out", default="data/processed/cohort.csv")
    s.add_argument("--format", choices=["longitudinal", "tabular"], default="longitudinal")
    s.add_argument("--source-type", default="byo")
    s.set_defaults(func=_cmd_ingest)

    s = sub.add_parser(
        "resilience",
        help=(
            "Research-only cyber-resilience audit "
            "(noise, L∞ stress, anomaly/abstain, membership probe)"
        ),
    )
    s.add_argument("--artifact", default=None)
    s.add_argument("--trust-pack", default=None)
    s.add_argument("--noise-std", type=float, default=0.1)
    s.add_argument("--n-repeats", type=int, default=3)
    s.add_argument(
        "--epsilon-z",
        type=float,
        default=0.5,
        help="Bounded L∞ feature-shift budget in training z-score units",
    )
    s.add_argument("--anomaly-contamination", type=float, default=0.05)
    s.add_argument(
        "--abstain-keep-frac",
        type=float,
        default=0.8,
        help="Keep lowest-anomaly fraction when refusing to score",
    )
    s.add_argument("--run-id", default=None, help="Also write reports/resilience/{run_id}.json")
    s.add_argument("--skip-poisoning", action="store_true")
    s.add_argument("--skip-xai", action="store_true")
    s.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow loading legacy .pkl artifacts (not recommended)",
    )
    s.add_argument("--out", default=None)
    s.set_defaults(func=_cmd_resilience)

    s = sub.add_parser(
        "federated-sim",
        help="Multi-site non-IID federated simulation sandbox (research-only)",
    )
    s.add_argument("--n-sites", type=int, default=3)
    s.add_argument("--n-samples", type=int, default=600)
    s.add_argument(
        "--epsilon-dp",
        type=float,
        default=None,
        help="Optional ε-DP noise budget on site metrics (research toy)",
    )
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=None)
    s.set_defaults(func=_cmd_federated_sim)

    args = p.parse_args(argv)
    if args.command == "train" and not args.data and not args.task:
        p.error("train requires --data and/or --task")
    if args.command == "train" and args.task and not args.data:
        from openhealth.task_spec import load_task

        args.data = load_task(args.task).suggested_path
        if not args.data:
            p.error("task has no suggested_path; pass --data")
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
