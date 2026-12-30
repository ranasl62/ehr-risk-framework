"""Safer artifact helpers around joblib pickle (research use).

Pickle/joblib can execute code. Only load artifacts you trust or whose SHA-256
matches the trust pack. This module does not replace pickle; it adds warnings,
hash checks, and a JSON metadata sidecar.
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
    "Only load files you trained or verified via trust-pack SHA-256."
)


def warn_untrusted_pickle(path: Path | str | None = None) -> None:
    msg = TRUSTED_LOAD_WARNING
    if path is not None:
        msg = f"{msg} path={path}"
    warnings.warn(msg, UserWarning, stacklevel=2)
    log.warning(msg)


def dump_artifact(obj: dict[str, Any], path: Path | str, *, write_sidecar: bool = True) -> Path:
    """Write joblib artifact and optional JSON sidecar with sha256 + keys."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, p)
    if write_sidecar:
        meta = {
            "format": "joblib_pickle",
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
            "keys": sorted(str(k) for k in obj.keys()) if isinstance(obj, dict) else [],
            "warning": TRUSTED_LOAD_WARNING,
        }
        side = p.with_suffix(p.suffix + ".meta.json")
        side.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return p


def load_artifact_checked(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    warn: bool = True,
) -> dict[str, Any]:
    """Load joblib artifact; optionally require matching SHA-256."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing model artifact: {p}")
    if warn:
        warn_untrusted_pickle(p)
    digest = sha256_file(p)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError(
            f"Artifact hash mismatch for {p}: got {digest}, expected {expected_sha256}"
        )
    art = joblib.load(p)
    if not isinstance(art, dict):
        raise TypeError(f"Expected dict artifact at {p}, got {type(art).__name__}")
    fc = art.get("feature_columns")
    if fc is not None:
        art["feature_columns"] = [str(c) for c in list(fc)]
    art["_artifact_sha256"] = digest
    return art


def read_sidecar(path: Path | str) -> dict[str, Any] | None:
    p = Path(path)
    side = p.with_suffix(p.suffix + ".meta.json")
    if not side.is_file():
        return None
    return json.loads(side.read_text(encoding="utf-8"))
