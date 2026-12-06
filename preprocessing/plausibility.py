"""Clinical plausibility / physiological range checks for CVD research features.

Research and education only — not a clinical gate or medical device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Generic CVD-oriented bounds for common teaching / synthetic feature names.
# Keys are matched case-insensitively against feature column names / aliases.
DEFAULT_CVD_RANGES: dict[str, tuple[float, float]] = {
    "age": (18.0, 120.0),
    "sbp": (60.0, 250.0),
    "dbp": (30.0, 150.0),
    "hr": (20.0, 250.0),
    "heart_rate": (20.0, 250.0),
    "glucose": (20.0, 800.0),
    "glucose_mean": (20.0, 800.0),
    "creatinine": (0.1, 20.0),
    "bmi": (10.0, 80.0),
    "cholesterol": (50.0, 600.0),
    "hdl": (5.0, 150.0),
    "ldl": (10.0, 400.0),
    "triglycerides": (20.0, 2000.0),
    "spo2": (50.0, 100.0),
    "temp": (30.0, 43.0),
    "temperature": (30.0, 43.0),
    "wbc": (0.1, 100.0),
    "hemoglobin": (3.0, 25.0),
    "sodium": (110.0, 170.0),
    "potassium": (1.5, 8.0),
}


@dataclass(frozen=True)
class PlausibilityFinding:
    feature: str
    value: float
    lo: float
    hi: float
    reason: str = "out_of_physiological_range"


def _alias_key(name: str) -> str:
    n = name.strip().lower()
    for token in ("_mean", "_last", "_min", "_max", "_std", "_first"):
        if n.endswith(token):
            base = n[: -len(token)]
            if base in DEFAULT_CVD_RANGES:
                return base
    return n


def range_for_feature(name: str, ranges: dict[str, tuple[float, float]] | None = None) -> tuple[float, float] | None:
    table = ranges or DEFAULT_CVD_RANGES
    key = _alias_key(name)
    if key in table:
        return table[key]
    # substring match for compound names (e.g. sys_bp_mean)
    for k, bounds in table.items():
        if k in key or key in k:
            return bounds
    return None


def check_feature_plausibility(
    features: dict[str, float],
    *,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Return findings for out-of-range scalar features."""
    findings: list[dict[str, Any]] = []
    for name, raw in features.items():
        try:
            val = float(raw)
        except (TypeError, ValueError):
            findings.append(
                {
                    "feature": name,
                    "value": raw,
                    "lo": None,
                    "hi": None,
                    "reason": "non_numeric",
                }
            )
            continue
        if not np.isfinite(val):
            findings.append(
                {
                    "feature": name,
                    "value": val,
                    "lo": None,
                    "hi": None,
                    "reason": "non_finite",
                }
            )
            continue
        bounds = range_for_feature(name, ranges)
        if bounds is None:
            continue
        lo, hi = bounds
        if val < lo or val > hi:
            findings.append(
                {
                    "feature": name,
                    "value": val,
                    "lo": lo,
                    "hi": hi,
                    "reason": "out_of_physiological_range",
                }
            )
    return {
        "ok": len(findings) == 0,
        "n_flagged": len(findings),
        "findings": findings,
        "disclaimer": (
            "Research physiological range checks only — not a clinical decision "
            "support rule and not validated for patient care."
        ),
    }


def check_matrix_plausibility(
    X: np.ndarray,
    feature_columns: list[str],
    *,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Row-wise plausibility summary for a feature matrix."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    if X.shape[1] != len(feature_columns):
        raise ValueError("feature_columns length must match n_features")
    row_flags = np.zeros(len(X), dtype=bool)
    cell_flags = 0
    for j, col in enumerate(feature_columns):
        bounds = range_for_feature(col, ranges)
        if bounds is None:
            continue
        lo, hi = bounds
        bad = (X[:, j] < lo) | (X[:, j] > hi) | ~np.isfinite(X[:, j])
        cell_flags += int(bad.sum())
        row_flags |= bad
    return {
        "ok": not bool(row_flags.any()),
        "n_rows": int(len(X)),
        "n_rows_flagged": int(row_flags.sum()),
        "row_flag_rate": float(row_flags.mean()) if len(X) else 0.0,
        "n_cells_flagged": int(cell_flags),
        "row_mask_flagged": row_flags.tolist(),
    }


def multivariate_sbp_dbp_rule(features: dict[str, float]) -> dict[str, Any] | None:
    """Flag when diastolic exceeds systolic among known BP fields."""
    sbp_keys = [k for k in features if _alias_key(k) in {"sbp", "sys_bp", "systolic"}]
    dbp_keys = [k for k in features if _alias_key(k) in {"dbp", "dia_bp", "diastolic"}]
    # also direct names
    for a, b in (("sbp", "dbp"), ("systolic", "diastolic")):
        if a in {k.lower() for k in features} and b in {k.lower() for k in features}:
            sbp_keys = sbp_keys or [k for k in features if k.lower() == a]
            dbp_keys = dbp_keys or [k for k in features if k.lower() == b]
    if not sbp_keys or not dbp_keys:
        return None
    try:
        sbp = float(features[sbp_keys[0]])
        dbp = float(features[dbp_keys[0]])
    except (TypeError, ValueError, KeyError):
        return None
    if np.isfinite(sbp) and np.isfinite(dbp) and dbp > sbp:
        return {
            "rule": "dbp_exceeds_sbp",
            "sbp_feature": sbp_keys[0],
            "dbp_feature": dbp_keys[0],
            "sbp": sbp,
            "dbp": dbp,
        }
    return None
