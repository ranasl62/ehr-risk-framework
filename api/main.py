import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.cors import CORSMiddleware

from explainability.explanation import build_patient_explanation
from inference.from_events import predict_from_events
from inference.predict import load_artifact, predict_dataframe, predict_row
from inference.validation import validate_feature_dict
from utils.config import MODEL_PATH, PROJECT_ROOT
from utils.eval_report import evaluation_aligned_with_manifest, load_evaluation_report_safe
from utils.json_safe import json_safe

from api.cors_config import parse_cors_origins
from api.data_io import max_upload_bytes
from api.middleware import RequestContextMiddleware, configure_api_logging
from api.production_middleware import BodySizeLimitMiddleware, RateLimitMiddleware
from api.researcher_routes import router as researcher_router
from api.framework_routes import router as framework_router
from api.security import require_api_key_if_configured
from openhealth import __version__ as OPENHEALTH_VERSION

log = logging.getLogger("ehr_api")

AuthDep = Depends(require_api_key_if_configured)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_api_logging()
    if os.environ.get("API_KEY", "").strip():
        log.warning("API_KEY is set; prediction routes require X-API-Key header.")
    else:
        log.info("API_KEY unset; prediction routes are open (development mode).")
    log.info("CORS allow_origins=%s", parse_cors_origins())
    yield


app = FastAPI(
    title="EHR Chronic Disease Risk API",
    version=OPENHEALTH_VERSION,
    description="Inference + researcher workbench (train/audit/shap jobs). For research and education only.",
    lifespan=lifespan,
)

# Runtime env ``CORS_ORIGINS`` (comma-separated). Empty → local :8080 / :4200 defaults.
_origins = parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(RequestContextMiddleware)

# Default 512 MiB so longitudinal extracts fit; override with MAX_BODY_BYTES / MAX_UPLOAD_BYTES.
# For files already on the server, prefer POST /v1/datasets/from-path (no HTTP body).
_max_body = int(os.environ.get("MAX_BODY_BYTES") or max_upload_bytes())
_rpm = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "0"))
if _rpm > 0:
    app.add_middleware(RateLimitMiddleware, per_minute=_rpm)
app.add_middleware(BodySizeLimitMiddleware, max_bytes=_max_body)

app.include_router(researcher_router)
app.include_router(framework_router)


class PatientFeaturesV1(BaseModel):
    """Fixed schema for the tabular demo (sample_ehr.csv) pipeline."""

    age: float = Field(..., ge=0, le=120)
    glucose: float = Field(..., ge=0)
    blood_pressure: float = Field(..., ge=0)
    cholesterol: float = Field(..., ge=0)


class FeaturesDict(BaseModel):
    """Feature vector aligned to `GET /v1/model/schema`."""

    features: dict[str, float]

    @field_validator("features")
    @classmethod
    def non_empty(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("features must be non-empty")
        return v


class PredictFeaturesBody(FeaturesDict):
    """Prediction request with optional patient-level explanation (default on)."""

    include_explanation: bool = True


class PredictBatchBody(BaseModel):
    """Score a tabular CSV already under the project (uploads / demo / raw)."""

    path: str = Field(..., description="Project-relative path to a feature CSV")
    id_column: str | None = "patient_id"
    max_rows: int = Field(default=50_000, ge=1, le=200_000)
    write_csv: bool = Field(
        default=True,
        description="When true, write scored CSV under reports/batch_scores/",
    )


class PredictFromEventsBody(BaseModel):
    """Score a longitudinal event CSV using the active model's feature recipe."""

    path: str = Field(..., description="Project-relative longitudinal events CSV")
    max_rows: int = Field(default=50_000, ge=1, le=200_000)
    write_csv: bool = True
    windows_days: list[int] | None = None
    window_days: int | None = None
    index_strategy: str | None = None
    index_time_col: str | None = None
    feature_inclusive: bool | None = None


@lru_cache(maxsize=1)
def get_artifact():
    from openhealth.safe_serialize import resolve_artifact_path

    path = resolve_artifact_path(MODEL_PATH)
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"No model at {MODEL_PATH}. Run: python -m training.train",
        )
    try:
        import os

        allow_pkl = os.environ.get("EHR_ALLOW_UNSAFE_PICKLE", "").strip() in {
            "1",
            "true",
            "yes",
        }
        return load_artifact(
            path,
            allow_unsafe_pickle=allow_pkl or path.suffix.lower() == ".pkl",
            require_hash=path.suffix.lower() == ".skops",
        )
    except ValueError as e:
        # Provenance / hash mismatch — fail closed
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model load failed: {e}") from e


def artifact_dep() -> dict[str, Any]:
    """Injectable model artifact (override in tests via `app.dependency_overrides`)."""
    return get_artifact()


ArtifactDep = Depends(artifact_dep)


def _predict_row_http(features: dict[str, float], artifact: dict[str, Any]) -> dict[str, Any]:
    try:
        return predict_row(features, artifact=artifact)
    except ValueError as e:
        msg = str(e)
        code = 422 if "hash" in msg.lower() or "sha256" in msg.lower() else 400
        raise HTTPException(status_code=code, detail=msg) from e


@app.get("/")
def home():
    return {
        "message": "EHR chronic disease risk prediction API",
        "docs": "/docs",
        "health": "/health",
        "ready": "/v1/ready",
        "meta": "/v1/meta",
        "schema": "/v1/model/schema",
        "metrics": "/v1/model/metrics",
        "predict": "/v1/predict",
        "explain": "/explain",
        "workspace": "/v1/workspace/status",
        "datasets": "/v1/datasets",
        "jobs": "/v1/jobs",
        "reports": "/v1/reports/summary",
        "security": "Set API_KEY env + X-API-Key header for protected routes when deployed.",
    }


@app.get("/health")
def health():
    """Liveness: process up and model file on disk (fast — use for k8s liveness)."""
    from openhealth.safe_serialize import resolve_artifact_path

    resolved = resolve_artifact_path(MODEL_PATH)
    present = resolved.exists()
    return {
        "status": "ok" if present else "degraded",
        "model_file_present": present,
        "model_path": str(resolved if present else MODEL_PATH),
    }


@app.get("/v1/ready")
def readiness():
    """Readiness: artifact loads successfully (use for load balancers; heavier than /health)."""
    import os

    from openhealth.safe_serialize import resolve_artifact_path

    path = resolve_artifact_path(MODEL_PATH)
    if not path.exists():
        return JSONResponse(
            status_code=503,
            content={
                "ready": False,
                "reason": "model_file_missing",
                "model_path": str(MODEL_PATH),
            },
        )
    try:
        allow_pkl = os.environ.get("EHR_ALLOW_UNSAFE_PICKLE", "").strip() in {
            "1",
            "true",
            "yes",
        } or path.suffix.lower() == ".pkl"
        load_artifact(path, allow_unsafe_pickle=allow_pkl)
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "ready": False,
                "reason": "model_load_failed",
                "model_path": str(path),
                "error": str(e),
            },
        )
    return {"ready": True, "model_path": str(path)}


@app.get("/v1/meta")
def api_meta():
    """Deployment metadata and governance (no PHI). Safe for public load balancers."""
    return {
        "api_version": app.version,
        "model_path_configured": str(MODEL_PATH),
        "model_file_present": __import__(
            "openhealth.safe_serialize", fromlist=["resolve_artifact_path"]
        ).resolve_artifact_path(MODEL_PATH).exists(),
        "clinical_use": "prohibited_without_validation",
        "description": (
            "For research and education only. Outputs are not clinical recommendations "
            "and are not intended for patient care. We are working toward broader "
            "general-purpose use in the future. Not FDA-cleared. Institutional policy "
            "and IRB govern access to real PHI."
        ),
        "documentation": {
            "architecture": "ARCHITECTURE.md",
            "data_schema": "docs/data_sources_and_schema.md",
            "how_it_helps": "docs/HOW_IT_HELPS.md",
            "mimic_lock": "docs/mimic_lock_checklist.md",
            "external_validation": "docs/external_validation.md",
            "limitations": "LIMITATIONS.md",
        },
        "contact": {
            "maintainer": "Md Rana Hossain",
            "email": ["support@larucare.com"],
        },
        "health": {"liveness": "/health", "readiness": "/v1/ready"},
    }


@app.get("/v1/model/schema")
def model_schema(_: bool = AuthDep, art: dict[str, Any] = ArtifactDep):
    return {
        "feature_columns": art["feature_columns"],
        "model_kind": art.get("model_kind", "unknown"),
        "calibrated": art.get("calibrated", False),
        "feature_engineering": art.get("feature_engineering", {}),
        "input_stats": art.get("input_stats"),
    }


@app.get("/v1/model/metrics")
def model_metrics(_: bool = AuthDep, art: dict[str, Any] = ArtifactDep):
    """Hold-out metrics from `reports/evaluation_report.json` if present (no PHI)."""
    ev = load_evaluation_report_safe()
    if not ev:
        raise HTTPException(
            status_code=503,
            detail="evaluation_report.json missing. Run: python -m training.train",
        )
    meta = ev.get("meta") or {}
    aligned = evaluation_aligned_with_manifest(art.get("training_manifest"), meta)
    payload = {
        "evaluation_aligned_with_loaded_artifact": aligned,
        "generated_at_utc": ev.get("generated_at_utc"),
        "threshold": ev.get("threshold"),
        "metrics": ev.get("metrics"),
        "meta_summary": {
            "split_method": (meta.get("feature_engineering") or {}).get("split_method"),
            "psi_train_vs_test_predicted_prob": meta.get("psi_train_vs_test_predicted_prob"),
            "bootstrap_roc_auc": meta.get("bootstrap_roc_auc"),
        },
    }
    return json_safe(payload)


@app.post("/predict")
def predict_legacy(
    features: PatientFeaturesV1,
    _: bool = AuthDep,
    artifact: dict[str, Any] = ArtifactDep,
):
    """Backward-compatible body: flat age, glucose, blood_pressure, cholesterol."""
    data = features.model_dump()
    out = _predict_row_http(data, artifact)
    return {
        "risk_score": out["risk_probability"],
        "risk_probability": out["risk_probability"],
        "risk_class": out["risk_class"],
        "risk_level": out["risk_level"],
    }


@app.post("/v1/predict")
def predict_v1(
    body: PredictFeaturesBody,
    _: bool = AuthDep,
    artifact: dict[str, Any] = ArtifactDep,
):
    """Production path: feature dict must match artifact `feature_columns` exactly."""
    out = _predict_row_http(body.features, artifact)
    resp: dict[str, Any] = {
        "risk_score": out["risk_probability"],
        "risk_probability": out["risk_probability"],
        "risk_class": out["risk_class"],
        "risk_level": out["risk_level"],
    }
    if body.include_explanation:
        resp["explanation"] = build_patient_explanation(artifact, body.features)
    return resp


@app.post("/v1/predict/batch")
def predict_batch(
    body: PredictBatchBody,
    _: bool = AuthDep,
    artifact: dict[str, Any] = ArtifactDep,
):
    """Score a feature CSV aligned to the active model (real-use cohort path)."""
    import pandas as pd

    p = Path(body.path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    else:
        p = p.resolve()
    try:
        p.relative_to(PROJECT_ROOT.resolve())
    except ValueError as e:
        raise HTTPException(status_code=400, detail="path must be under project root") from e
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"file not found: {body.path}")
    try:
        df = pd.read_csv(p)
        out = predict_dataframe(
            df,
            artifact,
            id_column=body.id_column,
            max_rows=body.max_rows,
        )
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    result: dict[str, Any] = {
        "source_path": str(p.relative_to(PROJECT_ROOT)),
        "n_rows": out["n_rows"],
        "summary": out["summary"],
        "feature_columns": out["feature_columns"],
        "rows": out["rows"] if out["n_rows"] <= 500 else out["rows"][:500],
        "rows_truncated": out["n_rows"] > 500,
    }
    if body.write_csv:
        out_dir = PROJECT_ROOT / "reports" / "batch_scores"
        out_dir.mkdir(parents=True, exist_ok=True)
        scored = pd.DataFrame(out["rows"])
        out_path = out_dir / f"{p.stem}_scored.csv"
        scored.to_csv(out_path, index=False)
        result["scored_csv"] = str(out_path.relative_to(PROJECT_ROOT))
    return json_safe(result)


@app.post("/v1/predict/from-events")
def predict_from_events_route(
    body: PredictFromEventsBody,
    _: bool = AuthDep,
    artifact: dict[str, Any] = ArtifactDep,
):
    """Longitudinal events → feature build (artifact FE meta) → cohort scores."""
    import pandas as pd

    p = Path(body.path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    else:
        p = p.resolve()
    try:
        p.relative_to(PROJECT_ROOT.resolve())
    except ValueError as e:
        raise HTTPException(status_code=400, detail="path must be under project root") from e
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"file not found: {body.path}")

    overrides: dict[str, Any] = {}
    if body.windows_days is not None:
        overrides["windows_days"] = tuple(body.windows_days)
    if body.window_days is not None:
        overrides["window_days"] = body.window_days
    if body.index_strategy is not None:
        overrides["index_strategy"] = body.index_strategy
    if body.index_time_col is not None:
        overrides["index_time_col"] = body.index_time_col
    if body.feature_inclusive is not None:
        overrides["feature_inclusive"] = body.feature_inclusive

    try:
        df = pd.read_csv(p)
        out = predict_from_events(
            df,
            artifact,
            max_rows=body.max_rows,
            fe_overrides=overrides or None,
        )
    except (ValueError, TypeError, KeyError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    result: dict[str, Any] = {
        "source_path": str(p.relative_to(PROJECT_ROOT)),
        "n_event_rows": out["n_event_rows"],
        "n_patients": out["n_patients"],
        "n_rows": out["n_rows"],
        "summary": out["summary"],
        "feature_columns": out["feature_columns"],
        "feature_engineering_used": out["feature_engineering_used"],
        "rows": out["rows"] if out["n_rows"] <= 500 else out["rows"][:500],
        "rows_truncated": out["n_rows"] > 500,
    }
    if body.write_csv:
        out_dir = PROJECT_ROOT / "reports" / "batch_scores"
        out_dir.mkdir(parents=True, exist_ok=True)
        scored = pd.DataFrame(out["rows"])
        out_path = out_dir / f"{p.stem}_from_events_scored.csv"
        scored.to_csv(out_path, index=False)
        result["scored_csv"] = str(out_path.relative_to(PROJECT_ROOT))
    return json_safe(result)


@app.post("/explain")
def explain_endpoint(
    body: FeaturesDict,
    _: bool = AuthDep,
    artifact: dict[str, Any] = ArtifactDep,
):
    """Patient-level interpretability JSON (SHAP or structured fallback)."""
    try:
        validate_feature_dict(
            body.features,
            required_columns=artifact["feature_columns"],
            allow_extra=False,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return build_patient_explanation(artifact, body.features)


@app.post("/predict/raw")
def predict_raw(
    patient: dict[str, Any],
    include_explanation: bool = Query(default=True),
    _: bool = AuthDep,
    artifact: dict[str, Any] = ArtifactDep,
):
    """
    Flat JSON object feature_name -> number. Optional query `include_explanation=false`.
    """
    try:
        flat = {k: float(v) for k, v in patient.items()}
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail="All feature values must be numeric") from e
    feat = {k: flat[k] for k in artifact["feature_columns"]}
    out = _predict_row_http(feat, artifact)
    resp: dict[str, Any] = {
        "risk_score": out["risk_probability"],
        "risk_probability": out["risk_probability"],
        "risk_level": out["risk_level"],
    }
    if include_explanation:
        resp["explanation"] = build_patient_explanation(artifact, feat)
    return resp
