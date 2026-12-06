"""Framework extensions: map, config, events, runs, adapters, worklist, fairness."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field  # Field used by job bodies

from api.jobs import (
    cancel_job,
    run_drift_job,
    run_fairness_job,
    run_resilience_job,
    submit_job,
    _job_public,
)
from api.security import require_api_key_if_configured
from utils.config import PROJECT_ROOT
from utils.json_safe import json_safe

router = APIRouter(prefix="/v1", tags=["framework"])
AuthDep = Depends(require_api_key_if_configured)


def _resolve_under_project(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    else:
        p = p.resolve()
    root = PROJECT_ROOT.resolve()
    try:
        p.relative_to(root)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="path must be under project root") from e
    return p


class MapPreviewBody(BaseModel):
    path: str


class MapImportBody(BaseModel):
    path: str
    mapping: dict[str, str | None]
    name: str = "mapped_import.csv"
    source_type: str = "byo"


class WorkspaceConfigBody(BaseModel):
    persona: Literal["researcher", "clinical_research"] | None = None
    active_task_id: str | None = None
    windows_days: list[int] | None = None
    horizon_days: int | None = None
    index_strategy: str | None = None
    index_time_col: str | None = None
    model_kind: Literal["logreg", "xgboost", "random_forest", "lightgbm"] | None = None
    compare_models: list[str] | None = None
    calibrate: bool | None = None
    split_by_patient: bool | None = None
    temporal_split: bool | None = None
    feature_inclusive: bool | None = None
    require_api_key: bool | None = None
    disclaimer_ack: bool | None = None
    active_run_id: str | None = None
    data_mode: Literal["synthetic", "real"] | None = None


class TaskUpsertBody(BaseModel):
    id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$")
    name: str
    description: str = ""
    target_column: str | None = "label"
    horizon_days: int | None = None
    index_strategy: str = "last_event"
    index_time_col: str | None = None
    windows_days: list[int] = Field(default_factory=lambda: [7, 30, 180])
    data_format: str = "longitudinal"
    suggested_path: str | None = None
    model_kind: str = "logreg"
    calibrate: bool = False
    split_by_patient: bool = True


class OmopImportBody(BaseModel):
    person: list[dict[str, Any]]
    measurement: list[dict[str, Any]] | None = None
    condition_occurrence: list[dict[str, Any]] | None = None
    name: str = "omop_import.csv"
    strict: bool = Field(
        default=False,
        description="When true, refuse imports that drop rows or lack value_as_number",
    )


class FhirImportBody(BaseModel):
    bundle: dict[str, Any] | list[Any]
    name: str = "fhir_import.csv"
    strict: bool = Field(
        default=False,
        description="When true, refuse Observations without valueQuantity.value",
    )


class WorklistBody(BaseModel):
    rows: list[dict[str, float]]
    include_explanation: bool = False


class FairnessJobBody(BaseModel):
    groups_path: str | None = None
    group_column: str = "age_band"
    require_groups: bool = Field(
        default=False,
        description="When true, fail the job if subgroups cannot be computed (no silent skip)",
    )


class ResilienceJobBody(BaseModel):
    run_id: str | None = None
    noise_std: float = 0.1
    n_repeats: int = Field(default=3, ge=1, le=20)
    random_state: int = 0
    epsilon_z: float = Field(
        default=0.5,
        ge=0.0,
        le=5.0,
        description="Bounded L∞ feature-shift budget in training z-score units",
    )
    anomaly_contamination: float = Field(default=0.05, gt=0.0, lt=0.5)
    abstain_keep_frac: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Fraction of lowest-anomaly rows to keep when refusing to score",
    )


class DriftJobBody(BaseModel):
    """Compare a reference cohort to a new extract (PSI on scores / features)."""

    reference_path: str = Field(..., description="Project-relative reference CSV")
    current_path: str = Field(..., description="Project-relative current/new cohort CSV")
    score_column: str | None = "risk_probability"
    include_feature_psi: bool = True
    n_bins: int = Field(default=10, ge=2, le=50)


@router.post("/datasets/map-preview")
def map_preview(body: MapPreviewBody, _: bool = AuthDep):
    from openhealth.events import emit
    from openhealth.schema_map import map_preview_path

    try:
        out = map_preview_path(_resolve_under_project(body.path))
        emit("map_preview", f"Preview mapping for {body.path}")
        return json_safe(out)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/datasets/map-import")
def map_import_route(body: MapImportBody, _: bool = AuthDep):
    from openhealth.events import emit
    from openhealth.schema_map import map_import

    try:
        meta = map_import(
            _resolve_under_project(body.path),
            body.mapping,
            name=body.name,
            source_type=body.source_type,
        )
        emit("dataset_imported", f"Mapped import {body.name}", path=meta.get("path"))
        return json_safe(meta)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/workspace/config")
def get_workspace_config(_: bool = AuthDep):
    from openhealth.config_store import effective_train_params, load_config

    cfg = load_config()
    return json_safe({"config": cfg, "effective_train": effective_train_params(cfg)})


@router.put("/workspace/config")
def put_workspace_config(body: WorkspaceConfigBody, _: bool = AuthDep):
    from openhealth.config_store import load_config, save_config
    from openhealth.events import emit

    cfg = load_config()
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    # allow explicit nulls for horizon via sentinel — only update provided fields
    for k, v in body.model_dump(exclude_unset=True).items():
        cfg[k] = v
    try:
        saved = save_config(cfg)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    emit("config_saved", "Workspace config updated", keys=list(updates.keys()))
    return json_safe({"config": saved})


@router.post("/tasks")
def upsert_task(body: TaskUpsertBody, _: bool = AuthDep):
    import yaml

    from openhealth.events import emit
    from openhealth.task_spec import TASKS_DIR

    if ".." in body.id or "/" in body.id:
        raise HTTPException(status_code=400, detail="invalid task id")
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    path = TASKS_DIR / f"{body.id}.yaml"
    doc = {
        "task": {"id": body.id, "name": body.name, "description": body.description},
        "target": {"column": body.target_column},
        "prediction": {
            "horizon_days": body.horizon_days,
            "index_strategy": body.index_strategy,
            "index_time_col": body.index_time_col,
        },
        "features": {"windows_days": body.windows_days},
        "data": {"format": body.data_format, "suggested_path": body.suggested_path},
        "training": {
            "model_kind": body.model_kind,
            "calibrate": body.calibrate,
            "split_by_patient": body.split_by_patient,
        },
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    emit("task_saved", f"Task {body.id} saved", task_id=body.id)
    return {"id": body.id, "path": str(path.relative_to(PROJECT_ROOT))}


@router.get("/events")
def get_events(limit: int = 50, _: bool = AuthDep):
    from openhealth.events import list_events

    return {"events": list_events(limit=limit)}


@router.get("/audit/data-ops")
def get_data_ops_audit(limit: int = 100, _: bool = AuthDep):
    """Reviewable import/delete/promote log (`reports/data_ops_audit.jsonl`)."""
    from openhealth.data_audit import recent_data_audit

    return {"entries": recent_data_audit(limit=limit), "path": "reports/data_ops_audit.jsonl"}


@router.get("/runs")
def get_runs(limit: int = 30, _: bool = AuthDep):
    from openhealth.runs import list_runs

    return json_safe({"runs": list_runs(limit=limit)})


@router.get("/runs/{run_id}")
def get_run_detail(run_id: str, _: bool = AuthDep):
    from openhealth.runs import get_run

    try:
        return json_safe(get_run(run_id))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


class PromoteBody(BaseModel):
    expected_sha256: str | None = Field(
        default=None,
        description="Optional checksum gate; defaults to trust_pack model.pkl sha256 when present",
    )


@router.post("/runs/{run_id}/promote")
def promote_run_route(
    run_id: str,
    request: Request,
    body: PromoteBody | None = None,
    _: bool = AuthDep,
):
    from openhealth.data_audit import actor_from_api_key, append_data_audit
    from openhealth.runs import promote_run

    try:
        out = promote_run(
            run_id,
            expected_sha256=(body.expected_sha256 if body else None),
        )
        append_data_audit(
            "run_promoted",
            f"Promoted run {run_id}",
            actor=actor_from_api_key(request.headers.get("X-API-Key")),
            run_id=run_id,
            model_path=out.get("model_path") if isinstance(out, dict) else None,
            sha256=out.get("sha256") if isinstance(out, dict) else None,
        )
        return json_safe(out)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/registry")
def get_registry(_: bool = AuthDep):
    from openhealth.registry import registry_status

    return json_safe(registry_status())


@router.post("/registry/rollback")
def registry_rollback(request: Request, _: bool = AuthDep):
    from openhealth.data_audit import actor_from_api_key, append_data_audit
    from openhealth.registry import rollback_active

    try:
        out = rollback_active()
        append_data_audit(
            "model_rollback",
            "Rolled back active model",
            actor=actor_from_api_key(request.headers.get("X-API-Key")),
            **{k: out.get(k) for k in ("restored_from", "sha256", "active_run_id")},
        )
        return json_safe(out)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.get("/reports/fairness")
def get_fairness_report(_: bool = AuthDep):
    import json

    from utils.config import REPORTS_DIR

    path = REPORTS_DIR / "fairness_report.json"
    if not path.is_file():
        return {"present": False, "skipped": True, "reason": "no fairness_report.json yet"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"invalid fairness report: {e}") from e
    return json_safe({"present": True, **data})


@router.get("/reports/thresholds")
def get_threshold_points(_: bool = AuthDep):
    """Operating-point table from the active model hold-out (research only)."""
    import joblib
    import numpy as np

    from training.evaluate import threshold_operating_points
    from training.reproduce_split import split_train_test_from_artifact
    from utils.config import MODEL_PATH, REPORTS_DIR

    path = REPORTS_DIR / "threshold_operating_points.json"
    if path.is_file():
        import json

        try:
            return json_safe({"present": True, **json.loads(path.read_text(encoding="utf-8"))})
        except Exception:
            pass
    from inference.predict import load_artifact
    from openhealth.safe_serialize import resolve_artifact_path

    art_path = resolve_artifact_path(MODEL_PATH)
    if not art_path.is_file():
        raise HTTPException(status_code=404, detail="model artifact missing — train first")
    try:
        art = load_artifact(
            art_path, allow_unsafe_pickle=art_path.suffix.lower() == ".pkl"
        )
        _, X_test, _, y_test, _, _ = split_train_test_from_artifact(art)
        proba = art["model"].predict_proba(X_test)[:, 1]
        y_true = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.asarray(y_test)
        rows = threshold_operating_points(y_true, proba)
    except (FileNotFoundError, ValueError, KeyError, TypeError) as e:
        raise HTTPException(
            status_code=404,
            detail=f"cannot compute thresholds from active model: {e}",
        ) from e
    out = {
        "present": True,
        "threshold": 0.5,
        "points": rows,
        "note": "Research operating points; not clinical decision thresholds.",
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    import json

    from utils.json_safe import json_safe as _js

    path.write_text(json.dumps(_js(out), indent=2), encoding="utf-8")
    return json_safe(out)


@router.post("/jobs/{job_id}/cancel")
def cancel_job_route(job_id: str, _: bool = AuthDep):
    rec = cancel_job(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="job not found")
    return _job_public(rec)


@router.post("/jobs/fairness")
def start_fairness(body: FairnessJobBody, _: bool = AuthDep):
    params = body.model_dump()
    try:
        rec = submit_job("fairness", lambda r: run_fairness_job(r, params))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return _job_public(rec)


@router.post("/jobs/resilience-audit")
def start_resilience(body: ResilienceJobBody | None = None, _: bool = AuthDep):
    """Research-only cyber-resilience audit (not a hospital cybersecurity product)."""
    params = (body or ResilienceJobBody()).model_dump()
    try:
        rec = submit_job("resilience_audit", lambda r: run_resilience_job(r, params))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return _job_public(rec)


@router.post("/jobs/resilience")
def start_resilience_v2(body: ResilienceJobBody | None = None, _: bool = AuthDep):
    """Alias for v2 cyber-resilience suite job (same worker as resilience-audit)."""
    return start_resilience(body, _)


@router.get("/resilience/{run_id}")
def get_resilience_by_run(run_id: str, _: bool = AuthDep):
    """Fetch cyber-resilience report for a run (research-only)."""
    import json
    import re

    from utils.config import REPORTS_DIR

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise HTTPException(status_code=400, detail="invalid run_id")
    candidates = [
        REPORTS_DIR / "resilience" / f"{run_id}.json",
        REPORTS_DIR / "runs" / run_id / "resilience_report.json",
        REPORTS_DIR / "resilience_report.json",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return {"present": False, "run_id": run_id, "reason": "no resilience report for run"}
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"invalid resilience report: {e}") from e
    return {"present": True, "run_id": run_id, "path": str(path), "report": body}


@router.post("/jobs/drift")
def start_drift(body: DriftJobBody, _: bool = AuthDep):
    """Population stability (PSI) between reference and current cohort CSVs."""
    params = body.model_dump()
    try:
        _resolve_under_project(params["reference_path"])
        _resolve_under_project(params["current_path"])
    except HTTPException:
        raise
    try:
        rec = submit_job("drift", lambda r: run_drift_job(r, params))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return _job_public(rec)


@router.get("/reports/resilience")
def get_resilience_report(_: bool = AuthDep):
    import json

    from utils.config import REPORTS_DIR

    path = REPORTS_DIR / "resilience_report.json"
    if not path.is_file():
        return {"present": False, "reason": "no resilience_report.json yet"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"invalid resilience report: {e}") from e
    return {"present": True, **json_safe(data)}


@router.get("/reports/drift")
def get_drift_report(_: bool = AuthDep):
    import json

    from utils.config import REPORTS_DIR

    path = REPORTS_DIR / "drift_report.json"
    if not path.is_file():
        return {"present": False, "reason": "no drift_report.json yet"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"invalid drift report: {e}") from e
    return {"present": True, **json_safe(data)}


@router.post("/datasets/from-omop")
def from_omop(body: OmopImportBody, request: Request, _: bool = AuthDep):
    from openhealth.adapters import import_omop_payload
    from openhealth.data_audit import actor_from_api_key, append_data_audit
    from openhealth.events import emit

    try:
        payload = body.model_dump()
        strict = bool(payload.pop("strict", False))
        payload.pop("name", None)
        meta = import_omop_payload(payload, name=body.name, strict=strict)
        append_data_audit(
            "dataset_imported",
            "OMOP import",
            actor=actor_from_api_key(request.headers.get("X-API-Key")),
            path=meta.get("path"),
            source_type="omop",
        )
        emit("dataset_imported", "OMOP import", path=meta.get("path"), source_type="omop")
        return json_safe(meta)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/datasets/from-fhir")
def from_fhir(body: FhirImportBody, request: Request, _: bool = AuthDep):
    from openhealth.adapters import import_fhir_payload
    from openhealth.data_audit import actor_from_api_key, append_data_audit
    from openhealth.events import emit

    try:
        meta = import_fhir_payload(body.bundle, name=body.name, strict=body.strict)
        append_data_audit(
            "dataset_imported",
            "FHIR import",
            actor=actor_from_api_key(request.headers.get("X-API-Key")),
            path=meta.get("path"),
            source_type="fhir",
        )
        emit("dataset_imported", "FHIR import", path=meta.get("path"), source_type="fhir")
        return json_safe(meta)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/worklist/predict")
def worklist_predict(body: WorklistBody, _: bool = AuthDep):
    from openhealth.clinical_audit import append_audit
    from openhealth.config_store import load_config

    cfg = load_config()
    if cfg.get("persona") == "clinical_research" and not cfg.get("disclaimer_ack"):
        raise HTTPException(
            status_code=403,
            detail="clinical_research persona requires disclaimer_ack in workspace config",
        )
    if not body.rows:
        raise HTTPException(status_code=400, detail="rows must be non-empty")
    if len(body.rows) > 200:
        raise HTTPException(status_code=400, detail="max 200 rows per worklist batch")

    from openhealth.api import predict

    results = []
    for i, row in enumerate(body.rows):
        try:
            results.append(predict(row))
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail={"message": str(e), "row_index": i},
            ) from e
    append_audit(
        "worklist_predict",
        {
            "n": len(results),
            "run_id": cfg.get("active_run_id"),
            "persona": cfg.get("persona"),
        },
    )
    return json_safe({"results": results, "n": len(results)})


@router.get("/worklist/audit")
def worklist_audit(limit: int = 50, _: bool = AuthDep):
    from openhealth.clinical_audit import recent_audit

    return {"audit": recent_audit(limit=limit)}


@router.get("/meta/framework")
def framework_meta(_: bool = AuthDep):
    return {
        "supported_models": ["logreg", "random_forest", "xgboost", "lightgbm"],
        "unsupported_models": ["lstm", "transformers"],
        "limitations": "/LIMITATIONS.md",
        "personas": ["researcher", "clinical_research"],
        "adapters": ["csv", "xlsx", "json", "sql", "omop_subset", "fhir_r4_subset"],
        "disclaimer": "For research and education only. Outputs are not clinical recommendations and are not intended for patient care. We are working toward broader general-purpose use in the future.",
    }
