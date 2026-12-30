"""Build and write resilience_report.json for trust packs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from openhealth.resilience.artifact_trust import verify_artifact_against_trust_pack
from openhealth.resilience.membership_probe import educational_membership_gap
from openhealth.resilience.tabular_perturb import tabular_noise_stress_test
from openhealth.safe_serialize import load_artifact_checked
from utils.json_safe import json_safe


def build_resilience_report(
    *,
    artifact_path: Path | str,
    trust_pack_path: Path | str | None = None,
    noise_std: float = 0.1,
    n_repeats: int = 3,
    random_state: int = 0,
) -> dict[str, Any]:
    """
    Load a trusted local artifact, run stress + membership probes on the
    artifact's stored split matrices when available.
    """
    art_path = Path(artifact_path)
    expected = None
    verify: dict[str, Any] | None = None
    if trust_pack_path is not None and Path(trust_pack_path).is_file():
        verify = verify_artifact_against_trust_pack(art_path, trust_pack_path)
        expected = verify.get("expected_sha256")

    art = load_artifact_checked(art_path, expected_sha256=None, warn=True)
    model = art["model"]
    _, X_test, _, y_test, X_train, y_train = _unpack_split(art)

    stress = tabular_noise_stress_test(
        model,
        np.asarray(X_test, dtype=float),
        np.asarray(y_test),
        noise_std=noise_std,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    mia = educational_membership_gap(
        model,
        np.asarray(X_train, dtype=float),
        np.asarray(X_test, dtype=float),
    )

    return {
        "research_only": True,
        "not_a_security_product": True,
        "artifact": str(art_path.resolve()),
        "artifact_sha256": art.get("_artifact_sha256"),
        "trust_pack_verify": verify,
        "expected_sha256_from_pack": expected,
        "tabular_stress": stress,
        "membership_probe": mia,
        "split_source": "artifact_holdout",
    }


def _unpack_split(art: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Return unused, X_test, unused, y_test, X_train, y_train from artifact split."""
    from training.reproduce_split import split_train_test_from_artifact

    X_train, X_test, y_train, y_test, _, _ = split_train_test_from_artifact(art)
    return None, X_test, None, y_test, X_train, y_train


def write_resilience_report(
    report: dict[str, Any],
    out_path: Path | str,
) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(report), indent=2), encoding="utf-8")
    return path
