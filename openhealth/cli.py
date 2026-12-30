"""CLI: ehr-ai start | train | evaluate | benchmark | predict | ingest | explain | report | init"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from utils.config import PROJECT_ROOT, REPORTS_DIR


def _docker_status() -> str:
    if not shutil.which("docker"):
        return "not found (native uvicorn path OK)"
    try:
        probe = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "installed but daemon not reachable (native uvicorn path OK)"
    if probe.returncode == 0:
        return "OK"
    return "installed but daemon not running (native uvicorn path OK)"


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
    print(f"  model.pkl: {'present' if Path(MODEL_PATH).is_file() else 'not trained yet'}")
    print(f"  docker: {_docker_status()}")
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

    kwargs: dict = {"data_path": args.data or "data/raw/ehr_data.csv", "calibrate": args.calibrate}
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
            raw_arg = args.json
            payload_path = Path(raw_arg)
            try:
                is_payload_file = payload_path.is_file()
            except OSError:
                # Inline JSON can exceed filesystem name limits; treat as payload text.
                is_payload_file = False
            raw = payload_path.read_text(encoding="utf-8") if is_payload_file else raw_arg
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

    from preprocessing.data_source import DataSourceError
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
    print(json.dumps(meta, indent=2, default=str))
    return 0


def _cmd_resilience(args: argparse.Namespace) -> int:
    from openhealth.resilience.report import build_resilience_report, write_resilience_report
    from utils.config import MODEL_PATH

    artifact = Path(args.artifact or MODEL_PATH)
    trust = Path(args.trust_pack) if args.trust_pack else (REPORTS_DIR / "trust_pack.json")
    report = build_resilience_report(
        artifact_path=artifact,
        trust_pack_path=trust if trust.is_file() else None,
        noise_std=args.noise_std,
        n_repeats=args.n_repeats,
    )
    out = Path(args.out or (REPORTS_DIR / "resilience_report.json"))
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    write_resilience_report(report, out)
    print(f"Resilience report (research-only) → {out}")
    gap = (report.get("membership_probe") or {}).get("abs_gap")
    print(f"  membership abs_gap={gap}")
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
    s.add_argument("--data", default=None, help="CSV path (overrides task suggested_path)")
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
        help="Research-only integrity stress test (noise / membership probe)",
    )
    s.add_argument("--artifact", default=None)
    s.add_argument("--trust-pack", default=None)
    s.add_argument("--noise-std", type=float, default=0.1)
    s.add_argument("--n-repeats", type=int, default=3)
    s.add_argument("--out", default=None)
    s.set_defaults(func=_cmd_resilience)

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
