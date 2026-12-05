"""`python -m nvda.api` starts the service on :8000 (config from environment)."""
from __future__ import annotations

import os
import sys

import uvicorn

from nvda.config import Config, ConfigError


def main() -> None:
    try:
        cfg = Config.from_env(os.environ)
    except ConfigError as exc:
        sys.exit(f"configuration error: {exc}")
    from nvda.api.app import create_app

    uvicorn.run(create_app(cfg, bootstrap=True), host=os.environ.get("HOST", "0.0.0.0"),  # noqa: S104
                port=int(os.environ.get("PORT", "8000")), log_level="info")


if __name__ == "__main__":
    main()
