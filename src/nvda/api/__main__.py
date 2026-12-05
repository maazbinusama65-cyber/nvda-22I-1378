"""`python -m nvda.api` starts the service on :8000 (config from environment plus saved instructor overrides)."""
from __future__ import annotations

import logging
import os
import sys

import uvicorn

from nvda.config import Config, ConfigError
from nvda.overrides import effective_env

log = logging.getLogger("nvda.api")


def resolve_config(env: dict[str, str]) -> tuple[Config, bool]:
    """Return (config, needs_setup).

    If replay is requested but its connection values are missing and the settings popup is enabled, start in a
    setup-only state (offline config, no listener) so the instructor can fill the values in from the browser.
    """
    try:
        return Config.from_env(env), False
    except ConfigError as exc:
        wants_replay = (env.get("DATA_MODE") or "").strip().lower() == "replay"
        if wants_replay and env.get("SETUP_ADMIN_KEY", "").strip() and (env.get("ROLL_NO") or "").strip():
            log.warning("replay settings incomplete (%s); starting in setup mode, listener disabled", exc)
            return Config.from_env({**env, "DATA_MODE": "offline"}), True
        raise


def main() -> None:
    env = effective_env(os.environ)
    try:
        cfg, needs_setup = resolve_config(env)
    except ConfigError as exc:
        sys.exit(f"configuration error: {exc}")
    from nvda.api.app import create_app

    app = create_app(cfg, bootstrap=True, autostart=not needs_setup, needs_setup=needs_setup)
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"),  # noqa: S104
                port=int(os.environ.get("PORT", "8000")), log_level="info")


if __name__ == "__main__":
    main()
