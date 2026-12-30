"""Train the bundled demo model when the API artifact is missing."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from utils.config import PROJECT_ROOT, resolve_model_path

log = logging.getLogger("ehr_api")

_DISABLED = {"0", "false", "no", "off"}


def auto_train_enabled() -> bool:
    raw = os.environ.get("EHR_AUTO_TRAIN_DEMO", "1").strip().lower()
    return raw not in _DISABLED


def model_file_ready(path: Path | None = None) -> bool:
    artifact = path or resolve_model_path()
    return artifact.is_file() and artifact.stat().st_size > 0


def demo_csv_path() -> Path | None:
    for candidate in (
        PROJECT_ROOT / "data" / "raw" / "ehr_data.csv",
        PROJECT_ROOT / "data" / "demo" / "ehr_data.csv",
    ):
        if candidate.is_file():
            return candidate
    return None


def ensure_demo_model() -> bool:
    """Return True when a non-empty model artifact is present after this call."""
    path = resolve_model_path()
    if model_file_ready(path):
        return True
    if not auto_train_enabled():
        log.info("Demo auto-train disabled; model missing at %s", path)
        return False
    demo = demo_csv_path()
    if demo is None:
        log.error("Demo CSV missing; cannot auto-train %s", path)
        return False
    log.warning("Training bundled demo model because %s is missing", path)
    cmd = [
        sys.executable,
        "-m",
        "training.train",
        "--format",
        "longitudinal",
        "--data",
        str(demo),
        "--model",
        "logreg",
        "--split-by-patient",
        "--out",
        str(path),
    ]
    try:
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        log.error("Demo auto-train failed: %s", exc)
        return False
    return model_file_ready(path)
