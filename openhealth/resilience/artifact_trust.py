"""Verify model artifacts against trust-pack SHA-256 digests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from training.manifest import sha256_file


def verify_artifact_against_trust_pack(
    artifact_path: Path | str,
    trust_pack_path: Path | str,
    *,
    artifact_key: str = "model.pkl",
) -> dict[str, Any]:
    """
    Return a verification record.

    Raises FileNotFoundError if paths missing.
    Does not raise on hash mismatch — returns ok=False for audit reports.
    """
    art = Path(artifact_path)
    tp = Path(trust_pack_path)
    if not art.is_file():
        raise FileNotFoundError(f"artifact missing: {art}")
    if not tp.is_file():
        raise FileNotFoundError(f"trust pack missing: {tp}")

    pack = json.loads(tp.read_text(encoding="utf-8"))
    artifacts = pack.get("artifacts") or {}
    meta = artifacts.get(artifact_key) or {}
    expected = meta.get("sha256")
    actual = sha256_file(art)
    if not expected:
        return {
            "ok": False,
            "reason": f"no sha256 for {artifact_key} in trust pack",
            "actual_sha256": actual,
            "expected_sha256": None,
            "artifact": str(art),
            "trust_pack": str(tp),
        }
    ok = str(expected).lower() == actual.lower()
    return {
        "ok": ok,
        "reason": None if ok else "sha256 mismatch",
        "actual_sha256": actual,
        "expected_sha256": expected,
        "artifact": str(art),
        "trust_pack": str(tp),
        "artifact_key": artifact_key,
    }
