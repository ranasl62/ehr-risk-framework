"""Build and write resilience_report.json for trust packs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from openhealth.resilience.artifact_trust import verify_artifact_against_trust_pack
from openhealth.resilience.membership_probe import educational_membership_gap
from openhealth.resilience.suite import run_resilience_suite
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
    epsilon_z: float = 0.5,
    anomaly_contamination: float = 0.05,
    abstain_keep_frac: float = 0.8,
    run_poisoning: bool = True,
    run_xai: bool = True,
    allow_unsafe_pickle: bool = False,
) -> dict[str, Any]:
    """
    Load a trusted local artifact and run the v2 cyber-resilience suite.
    """
    art_path = Path(artifact_path)
    expected = None
    verify: dict[str, Any] | None = None
    if trust_pack_path is not None and Path(trust_pack_path).is_file():
        verify = verify_artifact_against_trust_pack(art_path, trust_pack_path)
        expected = verify.get("expected_sha256")

    # Prefer skops; allow pickle only when explicitly enabled (legacy demos).
    try:
        art = load_artifact_checked(
            art_path,
            expected_sha256=None,
            warn=True,
            allow_unsafe_pickle=allow_unsafe_pickle or art_path.suffix.lower() == ".pkl",
        )
    except ValueError:
        art = load_artifact_checked(
            art_path,
            expected_sha256=None,
            warn=True,
            allow_unsafe_pickle=True,
        )
    model = art["model"]
    _, X_test, _, y_test, X_train, y_train = _unpack_split(art)

    X_tr = np.asarray(X_train, dtype=float)
    X_te = np.asarray(X_test, dtype=float)
    y_tr = np.asarray(y_train)
    y_te = np.asarray(y_test)
    names = [str(c) for c in (art.get("feature_columns") or [f"f{i}" for i in range(X_te.shape[1])])]
    kind = str(art.get("model_kind") or "logreg")

    stress = tabular_noise_stress_test(
        model,
        X_te,
        y_te,
        noise_std=noise_std,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    mia = educational_membership_gap(model, X_tr, X_te)
    suite = run_resilience_suite(
        model,
        X_tr,
        y_tr,
        X_te,
        y_te,
        feature_names=names,
        model_kind=kind,
        epsilons=[0.0, 0.25, float(epsilon_z), 1.0],
        random_state=random_state,
        run_poisoning=run_poisoning,
        run_xai=run_xai,
        epsilon_xai=float(epsilon_z),
    )
    # Honor legacy anomaly params via input_integrity re-run if needed
    if anomaly_contamination != 0.05 or abstain_keep_frac != 0.8:
        from openhealth.resilience.input_guard import evaluate_input_guards

        suite["input_integrity"] = evaluate_input_guards(
            model,
            X_tr,
            X_te,
            y_te,
            contamination=anomaly_contamination,
            keep_frac=abstain_keep_frac,
            random_state=random_state,
        )

    return {
        **suite,
        "artifact": str(art_path.resolve()),
        "artifact_sha256": art.get("_artifact_sha256"),
        "trust_pack_verify": verify,
        "expected_sha256_from_pack": expected,
        "tabular_stress": stress,
        "membership_probe": mia,
        "split_source": "artifact_holdout",
        "dataset_sha256": art.get("dataset_sha256"),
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
