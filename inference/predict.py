from pathlib import Path
from typing import Any

import joblib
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


def load_artifact(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path or MODEL_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Missing model artifact: {p}. Run: python -m training.train")
    try:
        from openhealth.safe_serialize import warn_untrusted_pickle

        warn_untrusted_pickle(p)
    except Exception:
        pass
    art: dict[str, Any] = joblib.load(p)
    fc = art.get("feature_columns")
    if fc is not None:
        art["feature_columns"] = [str(c) for c in list(fc)]
    return art


def predict_row(features: dict[str, float], artifact: dict | None = None) -> dict[str, Any]:
    art = artifact or load_artifact()
    model = art["model"]
    cols: list[str] = art["feature_columns"]
    validate_feature_dict(features, required_columns=cols, allow_extra=False)
    row = np.array([[float(features[c]) for c in cols]])
    proba = float(model.predict_proba(row)[0, 1])
    cls = int(model.predict(row)[0])
    return {
        "risk_probability": proba,
        "risk_class": cls,
        "risk_score": proba,
        "risk_level": risk_level_from_probability(proba),
    }


def predict_dataframe(
    df,
    artifact: dict | None = None,
    *,
    id_column: str | None = "patient_id",
    max_rows: int = 50_000,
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
        rows.append(item)

    return {
        "n_rows": len(rows),
        "feature_columns": cols,
        "rows": rows,
        "summary": {
            "mean_risk": float(np.mean(proba)),
            "high_risk_n": int(np.sum(proba > 0.7)),
            "medium_risk_n": int(np.sum((proba > 0.4) & (proba <= 0.7))),
            "low_risk_n": int(np.sum(proba <= 0.4)),
        },
    }
