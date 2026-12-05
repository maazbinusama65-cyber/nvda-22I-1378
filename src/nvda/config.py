"""Runtime configuration from environment variables (connection settings only).

Decision thresholds (drift, quality gate) are deliberately NOT configurable here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

MODES = ("offline", "replay")
MIN_BARS_LIMIT, MAX_BARS_LIMIT = 1, 1500


class ConfigError(ValueError):
    """Environment is missing or inconsistent; the message says which variable and why."""


@dataclass(frozen=True)
class Config:
    roll_no: str
    data_mode: str
    dataset_path: str
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: str
    state_dir: str

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"

    @property
    def registry_dir(self) -> Path:
        return Path(self.state_dir) / "registry"

    @property
    def db_path(self) -> Path:
        return Path(self.state_dir) / "agent.sqlite"

    def redacted(self) -> dict[str, object]:
        data = dict(self.__dict__)
        data["market_api_token"] = "***" if self.market_api_token else ""
        return data

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "Config":
        def get(name: str, default: str = "") -> str:
            return (env.get(name) or default).strip()

        roll_no = get("ROLL_NO")
        if not roll_no:
            raise ConfigError("ROLL_NO is required (string, keep leading zeroes)")
        mode = get("DATA_MODE", "offline").lower()
        if mode not in MODES:
            raise ConfigError(f"DATA_MODE must be one of {MODES}, got {mode!r}")
        try:
            poll = float(get("POLL_SECONDS", "5"))
        except ValueError as exc:
            raise ConfigError("POLL_SECONDS must be a number") from exc
        if not poll > 0:
            raise ConfigError("POLL_SECONDS must be positive")
        try:
            limit = int(get("BARS_LIMIT", "750"))
        except ValueError as exc:
            raise ConfigError("BARS_LIMIT must be an integer") from exc
        if not MIN_BARS_LIMIT <= limit <= MAX_BARS_LIMIT:
            raise ConfigError(f"BARS_LIMIT must be between {MIN_BARS_LIMIT} and {MAX_BARS_LIMIT}")

        url, token, session = get("MARKET_API_URL"), get("MARKET_API_TOKEN"), get("SESSION_ID")
        if mode == "replay":
            missing = [n for n, v in (("MARKET_API_URL", url), ("MARKET_API_TOKEN", token), ("SESSION_ID", session)) if not v]
            if missing:
                raise ConfigError(f"DATA_MODE=replay requires {', '.join(missing)}")
            if not url.startswith(("http://", "https://")):
                raise ConfigError("MARKET_API_URL must be an http(s) base URL without /v1")
        return cls(
            roll_no=roll_no,
            data_mode=mode,
            dataset_path=get("DATASET_PATH", "/data/nvda.csv"),
            market_api_url=url.rstrip("/"),
            market_api_token=token,
            session_id=session,
            poll_seconds=poll,
            bars_limit=limit,
            evidence_path=get("EVIDENCE_PATH", "/evidence"),
            state_dir=get("STATE_DIR", "state"),
        )
