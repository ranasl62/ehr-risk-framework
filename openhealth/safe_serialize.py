"""Safe model artifact serialization (skops by default; pickle opt-in only).

Default path uses ``skops.io`` for the estimator plus a JSON sidecar for
non-estimator metadata and SHA-256 digests. Legacy ``.pkl`` / joblib loads
require ``allow_unsafe_pickle=True`` (CLI: ``--allow-unsafe-pickle``).

Research / education software — not a medical device.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import joblib

from training.manifest import sha256_file

log = logging.getLogger("openhealth.safe_serialize")

TRUSTED_LOAD_WARNING = (
    "Loading joblib/pickle model artifacts can execute arbitrary code. "
    "Only load files you trained or verified via trust-pack SHA-256. "
    "Prefer .skops artifacts."
)

# Metadata keys stored beside the estimator (not inside the skops blob).
_META_KEYS = (
    "feature_columns",
    "model_kind",
    "feature_engineering",
    "calibrated",
    "feature_importance",
    "shap_background",
    "input_stats",
    "training_manifest",
    "dataset_sha256",
    "artifact_format",
)


def warn_untrusted_pickle(path: Path | str | None = None) -> None:
    msg = TRUSTED_LOAD_WARNING
    if path is not None:
        msg = f"{msg} path={path}"
    warnings.warn(msg, UserWarning, stacklevel=2)
    log.warning(msg)


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def dump_artifact(
    obj: dict[str, Any],
    path: Path | str,
    *,
    write_sidecar: bool = True,
    allow_unsafe_pickle: bool = False,
    prefer_skops: bool = True,
) -> Path:
    """
    Persist a training artifact dict.

    When ``prefer_skops`` (default), writes ``*.skops`` for the estimator and a
    JSON sidecar for metadata + digests. Paths ending in ``.pkl`` are rewritten
    to ``.skops`` unless ``allow_unsafe_pickle`` is set.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(obj, dict) or "model" not in obj:
        raise TypeError("dump_artifact expects a dict artifact with a 'model' key")

    model = obj["model"]
    use_pickle = (p.suffix.lower() == ".pkl" and allow_unsafe_pickle) or (
        not prefer_skops and allow_unsafe_pickle
    )

    if use_pickle:
        warn_untrusted_pickle(p)
        joblib.dump(obj, p)
        fmt = "joblib_pickle"
        trusted: list[str] = []
        out = p
    else:
        if p.suffix.lower() == ".pkl":
            p = p.with_suffix(".skops")
        elif p.suffix.lower() != ".skops":
            p = p.with_suffix(p.suffix + ".skops") if p.suffix else Path(str(p) + ".skops")
        from skops.io import dump as skops_dump
        from skops.io import get_untrusted_types

        skops_dump(model, p)
        trusted = sorted(set(get_untrusted_types(file=str(p))))
        # Re-dump is unnecessary; types are recorded in the sidecar for load().
        fmt = "skops"
        out = p

    if write_sidecar:
        from utils.json_safe import json_safe

        def _sidecar_value(v: Any) -> Any:
            try:
                import numpy as np
                import pandas as pd

                if isinstance(v, pd.DataFrame):
                    return {"_type": "dataframe_omitted", "columns": [str(c) for c in v.columns], "n_rows": int(len(v))}
                if isinstance(v, pd.Series):
                    return {"_type": "series_omitted", "name": str(v.name), "n": int(len(v))}
                if isinstance(v, np.ndarray):
                    if v.size <= 64:
                        return json_safe(v.tolist())
                    return {"_type": "ndarray_omitted", "shape": list(v.shape), "dtype": str(v.dtype)}
            except Exception:  # pragma: no cover - defensive for exotic array-like inputs
                pass
            try:
                json.dumps(json_safe(v))
                return json_safe(v)
            except TypeError:
                return str(v)

        meta = {
            "format": fmt,
            "sha256": sha256_file(out),
            "bytes": out.stat().st_size,
            "keys": sorted(str(k) for k in obj.keys()),
            "trusted_types": trusted,
            "warning": TRUSTED_LOAD_WARNING if fmt == "joblib_pickle" else None,
        }
        for k in _META_KEYS:
            if k in obj:
                meta[k] = _sidecar_value(obj[k])
        # Persist remaining non-model keys for round-trip.
        for k, v in obj.items():
            if k == "model" or k in meta:
                continue
            try:
                meta.setdefault("extra", {})[k] = _sidecar_value(v)
            except Exception:  # pragma: no cover - sidecar conversion is best-effort
                meta.setdefault("extra_skipped", []).append(k)
        _sidecar_path(out).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out


def load_artifact_checked(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    warn: bool = True,
    allow_unsafe_pickle: bool = False,
    require_hash: bool = False,
) -> dict[str, Any]:
    """
    Load an artifact. ``.skops`` is preferred; ``.pkl`` requires
    ``allow_unsafe_pickle=True``. When ``require_hash`` or ``expected_sha256``
    is set, SHA-256 mismatch raises ``ValueError`` (fail closed).
    """
    p = Path(path)
    if not p.is_file():
        # Prefer sibling .skops when legacy .pkl path is requested.
        if p.suffix.lower() == ".pkl":
            alt = p.with_suffix(".skops")
            if alt.is_file():
                p = alt
            else:
                raise FileNotFoundError(f"Missing model artifact: {path}")
        else:
            raise FileNotFoundError(f"Missing model artifact: {p}")

    digest = sha256_file(p)
    side = read_sidecar(p)
    expected = expected_sha256
    if expected is None and side and side.get("sha256"):
        if require_hash or side.get("format") == "skops":
            expected = side["sha256"]
    if expected and digest.lower() != str(expected).lower():
        raise ValueError(
            f"Artifact hash mismatch for {p}: got {digest}, expected {expected}"
        )
    if require_hash and not expected:
        raise ValueError(f"No expected SHA-256 available for fail-closed load of {p}")

    if p.suffix.lower() == ".skops" or (side and side.get("format") == "skops"):
        from skops.io import load as skops_load

        trusted = list(side.get("trusted_types") or []) if side else []
        if not trusted:
            from skops.io import get_untrusted_types

            trusted = get_untrusted_types(file=str(p))
        model = skops_load(p, trusted=trusted)
        art: dict[str, Any] = {"model": model, "artifact_format": "skops"}
        if side:
            for k in _META_KEYS:
                if k in side:
                    art[k] = side[k]
            extra = side.get("extra") or {}
            if isinstance(extra, dict):
                art.update(extra)
    else:
        if not allow_unsafe_pickle:
            raise ValueError(
                f"Refusing to load pickle/joblib artifact {p} without "
                "allow_unsafe_pickle=True (prefer .skops)."
            )
        if warn:
            warn_untrusted_pickle(p)
        loaded = joblib.load(p)
        if not isinstance(loaded, dict):
            raise TypeError(f"Expected dict artifact at {p}, got {type(loaded).__name__}")
        art = loaded
        art["artifact_format"] = "joblib_pickle"

    if not isinstance(art, dict):  # pragma: no cover - guarded above for pickle; skops builds a dict
        raise TypeError(f"Expected dict artifact at {p}, got {type(art).__name__}")
    fc = art.get("feature_columns")
    if fc is not None:
        art["feature_columns"] = [str(c) for c in list(fc)]
    art["_artifact_sha256"] = digest
    art["_artifact_path"] = str(p.resolve())
    return art


def read_sidecar(path: Path | str) -> dict[str, Any] | None:
    p = Path(path)
    side = _sidecar_path(p)
    if not side.is_file():
        return None
    return json.loads(side.read_text(encoding="utf-8"))


def resolve_artifact_path(path: Path | str | None = None) -> Path:
    """Resolve MODEL_PATH preferring ``.skops`` when present."""
    from utils.config import MODEL_PATH

    p = Path(path or MODEL_PATH)
    skops = p.with_suffix(".skops") if p.suffix.lower() != ".skops" else p
    pkl = p.with_suffix(".pkl") if p.suffix.lower() != ".pkl" else p
    # Prefer skops when both exist (v2 default).
    if skops.is_file():
        return skops
    if p.is_file():
        return p
    if pkl.is_file():
        return pkl
    return p
