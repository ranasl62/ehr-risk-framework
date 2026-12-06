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
    artifact_key: str | None = None,
) -> dict[str, Any]:
    """
    Return a verification record.

    Raises FileNotFoundError if paths missing.
    Does not raise on hash mismatch — returns ok=False for audit reports.
    Tries ``model.skops`` then ``model.pkl`` when ``artifact_key`` is omitted.
    """
    art = Path(artifact_path)
    tp = Path(trust_pack_path)
    if not art.is_file():
        raise FileNotFoundError(f"artifact missing: {art}")
    if not tp.is_file():
        raise FileNotFoundError(f"trust pack missing: {tp}")

    pack = json.loads(tp.read_text(encoding="utf-8"))
    artifacts = pack.get("artifacts") or {}
    keys: list[str]
    if artifact_key:
        keys = [artifact_key]
    else:
        keys = []
        for candidate in (art.name, "model.skops", "model.pkl"):
            if candidate not in keys:
                keys.append(candidate)
    meta: dict[str, Any] = {}
    used_key = keys[0]
    for key in keys:
        if key in artifacts and (artifacts.get(key) or {}).get("sha256"):
            meta = artifacts.get(key) or {}
            used_key = key
            break
    else:
        meta = artifacts.get(keys[0]) or {}
        used_key = keys[0]
    expected = meta.get("sha256")
    actual = sha256_file(art)
    if not expected:
        return {
            "ok": False,
            "reason": f"no sha256 for {used_key} in trust pack",
            "actual_sha256": actual,
            "expected_sha256": None,
            "artifact": str(art),
            "trust_pack": str(tp),
            "artifact_key": used_key,
        }
    ok = str(expected).lower() == actual.lower()
    return {
        "ok": ok,
        "reason": None if ok else "sha256 mismatch",
        "actual_sha256": actual,
        "expected_sha256": expected,
        "artifact": str(art),
        "trust_pack": str(tp),
        "artifact_key": used_key,
    }
