"""Instructor-editable replay settings, persisted on the state volume.

Only the connection values needed for replay mode can be overridden. Drift thresholds, gate criteria, the roll
number and every secret that belongs to another service (Slack) are deliberately not in ALLOWED_KEYS.
Overrides win over the process environment, so the values set in the popup survive a container restart.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Mapping

log = logging.getLogger(__name__)

ALLOWED_KEYS = ("DATA_MODE", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID", "POLL_SECONDS", "BARS_LIMIT")
FILE_NAME = "runtime_overrides.json"


def overrides_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / FILE_NAME


def load_overrides(state_dir: str | Path) -> dict[str, str]:
    """Read saved overrides; a missing or corrupt file means 'none' rather than a failed start."""
    path = overrides_path(state_dir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("ignoring unreadable overrides file %s", path)
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: str(v) for k, v in raw.items() if k in ALLOWED_KEYS}


def save_overrides(state_dir: str | Path, values: Mapping[str, str]) -> dict[str, str]:
    """Atomically write the merged overrides (owner-only permissions); returns what was stored."""
    unknown = sorted(set(values) - set(ALLOWED_KEYS))
    if unknown:
        raise ValueError(f"not an overridable setting: {', '.join(unknown)}")
    merged = {**load_overrides(state_dir), **{k: str(v) for k, v in values.items()}}
    path = overrides_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".overrides-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, sort_keys=True)
        try:
            os.chmod(tmp, 0o600)
        except OSError:  # not supported on every filesystem; the state volume is private anyway
            pass
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return merged


def effective_env(env: Mapping[str, str]) -> dict[str, str]:
    """Process environment with the saved overrides applied on top."""
    state_dir = (env.get("STATE_DIR") or "state").strip()
    return {**env, **load_overrides(state_dir)}
