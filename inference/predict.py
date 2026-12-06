from pathlib import Path
from typing import Any

import numpy as np

from inference.validation import validate_feature_dict
from utils.config import MODEL_PATH


def risk_level_from_probability(
    p: float,
    high: float = 0.7,
    mid: float = 0.4,
) -> str:
    if p > high:
        return "high"
    if p > mid:
        return "medium"
    return "low"


def load_artifact(
    path: str | Path | None = None,
    *,
    expected_sha256: str | None = None,
    allow_unsafe_pickle: bool = False,
    require_hash: bool = False,
) -> dict[str, Any]:
    """Load model artifact (skops preferred; pickle only with allow_unsafe_pickle)."""
    from openhealth.safe_serialize import load_artifact_checked, resolve_artifact_path

    p = resolve_artifact_path(path or MODEL_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Missing model artifact: {p}. Run: python -m training.train")
    return load_artifact_checked(
        p,
        expected_sha256=expected_sha256,
        warn=True,
        allow_unsafe_pickle=allow_unsafe_pickle,
        require_hash=require_hash,
    )


def predict_row(
    features: dict[str, float],
    artifact: dict | None = None,
    *,
    apply_guards: bool = True,
    mid_low: float = 0.4,
    mid_high: float = 0.6,
) -> dict[str, Any]:
    art = artifact or load_artifact()
    model = art["model"]
    cols: list[str] = art["feature_columns"]
    validate_feature_dict(features, required_columns=cols, allow_extra=False)
    row = np.array([[float(features[c]) for c in cols]])
    proba = float(model.predict_proba(row)[0, 1])
    cls = int(model.predict(row)[0])
    out: dict[str, Any] = {
        "risk_probability": proba,
        "risk_class": cls,
        "risk_score": proba,
        "risk_level": risk_level_from_probability(proba),
        "artifact_sha256": art.get("_artifact_sha256"),
        "artifact_format": art.get("artifact_format"),
    }
    if apply_guards:
        from inference.abstention import decide_abstention
        from preprocessing.plausibility import (
            check_feature_plausibility,
            multivariate_sbp_dbp_rule,
        )

        plaus = check_feature_plausibility(features)
        multi = multivariate_sbp_dbp_rule(features)
        if multi:
            plaus = dict(plaus)
            plaus["ok"] = False
            plaus["findings"] = list(plaus.get("findings") or []) + [multi]
            plaus["n_flagged"] = len(plaus["findings"])
        decision = decide_abstention(
            probability=proba,
            plausibility_ok=bool(plaus["ok"]),
            mid_low=mid_low,
            mid_high=mid_high,
        )
        out["plausibility"] = plaus
        out["abstention"] = decision
        out["decision"] = decision["decision"]
    return out


def predict_dataframe(
    df,
    artifact: dict | None = None,
    *,
    id_column: str | None = "patient_id",
    max_rows: int = 50_000,
    apply_guards: bool = True,
) -> dict[str, Any]:
    """Score a tabular feature frame aligned to ``artifact['feature_columns']``.

    Extra columns are ignored; missing required columns raise ``ValueError``.
    Returns row-level scores plus a compact summary (real-use batch path).
    """
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if len(df) == 0:
        raise ValueError("dataframe is empty")
    if len(df) > max_rows:
        raise ValueError(f"Refusing to score more than {max_rows} rows in one request")

    art = artifact or load_artifact()
    model = art["model"]
    cols: list[str] = [str(c) for c in art["feature_columns"]]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing[:12]}")

    matrix = df[cols].apply(pd.to_numeric, errors="coerce")
    if matrix.isna().any().any():
        bad = [c for c in cols if matrix[c].isna().any()]
        raise ValueError(f"Non-numeric or missing values in columns: {bad[:12]}")

    X = matrix.to_numpy(dtype=float)
    proba = model.predict_proba(X)[:, 1]
    cls = model.predict(X).astype(int)

    plaus_mask = None
    if apply_guards:
        from preprocessing.plausibility import check_matrix_plausibility

        plaus_mask = np.asarray(
            check_matrix_plausibility(X, cols)["row_mask_flagged"], dtype=bool
        )

    rows: list[dict[str, Any]] = []
    for i in range(len(df)):
        item: dict[str, Any] = {
            "row_index": i,
            "risk_probability": float(proba[i]),
            "risk_score": float(proba[i]),
            "risk_class": int(cls[i]),
            "risk_level": risk_level_from_probability(float(proba[i])),
        }
        if id_column and id_column in df.columns:
            item[id_column] = df.iloc[i][id_column]
        if apply_guards:
            from inference.abstention import decide_abstention

            item["decision"] = decide_abstention(
                probability=float(proba[i]),
                plausibility_ok=not bool(plaus_mask[i]) if plaus_mask is not None else True,
            )["decision"]
        rows.append(item)

    return {
        "n_rows": len(rows),
        "feature_columns": cols,
        "rows": rows,
        "artifact_sha256": art.get("_artifact_sha256"),
        "summary": {
            "mean_risk": float(np.mean(proba)),
            "high_risk_n": int(np.sum(proba > 0.7)),
            "medium_risk_n": int(np.sum((proba > 0.4) & (proba <= 0.7))),
            "low_risk_n": int(np.sum(proba <= 0.4)),
            "n_defer": int(sum(1 for r in rows if r.get("decision") == "DEFER_TO_CLINICIAN")),
        },
    }
