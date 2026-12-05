"""Model persistence with a hash-verified manifest.

joblib uses pickle, which must never load untrusted bytes. `load_model` therefore refuses any
file whose SHA-256 does not match the manifest written at save time.
"""
from __future__ import annotations

import hashlib
import io
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn


class ModelIntegrityError(RuntimeError):
    """The model file is missing its manifest or does not match the recorded hash."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(path: str | Path) -> Path:
    return Path(path).with_suffix(".json")


def save_model(
    model: object,
    path: str | Path,
    *,
    model_version: str,
    trained_through: str,
    data_sha256: str | None,
    feature_columns: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the model and a sidecar manifest; returns the manifest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)

    manifest: dict[str, Any] = {
        "model_version": model_version,
        "model_sha256": sha256_file(target),
        "trained_through": trained_through,
        "data_sha256": data_sha256,
        "feature_columns": list(feature_columns),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "libraries": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "extra": dict(extra or {}),
    }
    manifest_path(target).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    sidecar = manifest_path(path)
    if not sidecar.is_file():
        raise ModelIntegrityError(f"manifest not found for {path}")
    return json.loads(sidecar.read_text(encoding="utf-8"))


def load_model(path: str | Path, expected_sha256: str | None = None) -> object:
    """Load a model only after its bytes match the manifest hash (and `expected_sha256` if given).

    The manifest sits beside the model, so on its own it only detects corruption. Pass
    `expected_sha256` from a source the model writer cannot reach (for example a tracked
    evidence file) to defend against replacement. The file is read once, hashed, and loaded
    from those same bytes, so it cannot change between the check and the load.
    """
    manifest = load_manifest(path)
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    for label, expected in (("manifest", manifest["model_sha256"]), ("pinned", expected_sha256)):
        if expected is not None and actual != expected:
            raise ModelIntegrityError(f"hash mismatch for {path}: {label} expects {expected}, got {actual}")
    return joblib.load(io.BytesIO(data))
