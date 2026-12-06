"""Calibration-aware abstention / refuse-to-score for research inference.

Combines uncertainty bands, physiological anomalies, and OOD scores.
Returns ACCEPT or DEFER_TO_CLINICIAN. Research/education only — not SaMD.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

Decision = Literal["ACCEPT", "DEFER_TO_CLINICIAN"]


def uncertainty_band_defer(
    probability: float,
    *,
    low: float = 0.4,
    high: float = 0.6,
) -> bool:
    """Defer when predicted risk sits in an indeterminate mid band."""
    p = float(probability)
    return low <= p <= high


def decide_abstention(
    *,
    probability: float,
    plausibility_ok: bool = True,
    ood_flagged: bool = False,
    poison_flagged: bool = False,
    uncertainty_defer: bool | None = None,
    mid_low: float = 0.4,
    mid_high: float = 0.6,
) -> dict[str, Any]:
    """
    Combine guards into a research abstention decision.

    Any hard integrity flag → DEFER_TO_CLINICIAN. Optional mid-probability
    uncertainty band also defers.
    """
    reasons: list[str] = []
    if not plausibility_ok:
        reasons.append("physiological_plausibility")
    if ood_flagged:
        reasons.append("ood_anomaly")
    if poison_flagged:
        reasons.append("poison_guard")
    if uncertainty_defer is None:
        uncertainty_defer = uncertainty_band_defer(probability, low=mid_low, high=mid_high)
    if uncertainty_defer:
        reasons.append("uncertainty_band")

    decision: Decision = "DEFER_TO_CLINICIAN" if reasons else "ACCEPT"
    return {
        "decision": decision,
        "reasons": reasons,
        "risk_probability": float(probability),
        "disclaimer": (
            "Research abstention helper only — not a clinical refuse-to-score "
            "gate, not FDA-cleared, and not a substitute for clinician judgment."
        ),
    }


def batch_decide(
    probabilities: np.ndarray,
    *,
    plausibility_row_flags: np.ndarray | None = None,
    ood_flags: np.ndarray | None = None,
    poison_flags: np.ndarray | None = None,
    mid_low: float = 0.4,
    mid_high: float = 0.6,
) -> dict[str, Any]:
    probs = np.asarray(probabilities, dtype=float)
    n = len(probs)
    plaus = (
        np.asarray(plausibility_row_flags, dtype=bool)
        if plausibility_row_flags is not None
        else np.zeros(n, dtype=bool)
    )
    ood = np.asarray(ood_flags, dtype=bool) if ood_flags is not None else np.zeros(n, dtype=bool)
    poison = (
        np.asarray(poison_flags, dtype=bool)
        if poison_flags is not None
        else np.zeros(n, dtype=bool)
    )
    decisions = []
    for i in range(n):
        decisions.append(
            decide_abstention(
                probability=float(probs[i]),
                plausibility_ok=not bool(plaus[i]),
                ood_flagged=bool(ood[i]),
                poison_flagged=bool(poison[i]),
                mid_low=mid_low,
                mid_high=mid_high,
            )
        )
    n_defer = sum(1 for d in decisions if d["decision"] == "DEFER_TO_CLINICIAN")
    return {
        "n_rows": n,
        "n_accept": n - n_defer,
        "n_defer": n_defer,
        "defer_rate": float(n_defer / n) if n else 0.0,
        "rows": decisions,
    }
