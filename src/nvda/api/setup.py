"""Instructor settings popup (home page + admin-key gated API).

Security model, because this is reachable from the internet once deployed:
- disabled entirely unless SETUP_ADMIN_KEY is set; the key is only ever compared in constant time
- every read of saved settings and every write needs the key in the X-Admin-Key header (a custom header, so a
  cross-site form post cannot carry it); repeated failures lock the endpoints for a minute
- the instructor token is write-only: it is never returned, logged or echoed in an error
- only the replay connection settings in `nvda.overrides.ALLOWED_KEYS` can change; thresholds stay frozen in code
The page itself is static, uses a per-request CSP nonce and no inline handlers. Put the service behind HTTPS
(or an SSH tunnel) before typing the key or token: plain HTTP would expose them on the wire.
"""
from __future__ import annotations

import hmac
import os
import re
import secrets
import signal
import threading
import time
from pathlib import Path
from typing import Callable

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from nvda.config import Config, ConfigError
from nvda.overrides import load_overrides, save_overrides

MAX_FAILURES, LOCKOUT_SECONDS = 5, 60.0
RESTART_DELAY_SECONDS = 1.0
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
MAX_FIELD_LENGTH = 512
HTML_PATH = Path(__file__).with_name("setup.html")


class ReplaySettings(BaseModel):
    data_mode: str = "replay"
    market_api_url: str = ""
    market_api_token: str = ""  # blank keeps the saved token
    session_id: str = ""
    poll_seconds: float | None = None
    bars_limit: int | None = None


def default_restart() -> None:
    """Ask the process to stop shortly after the response is sent; the container restart policy brings it back."""
    threading.Timer(RESTART_DELAY_SECONDS, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()


class _Lockout:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock, self._failures, self._locked_until = clock, 0, 0.0
        self._lock = threading.Lock()

    def locked(self) -> bool:
        with self._lock:
            return self._clock() < self._locked_until

    def fail(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._locked_until, self._failures = self._clock() + LOCKOUT_SECONDS, 0

    def ok(self) -> None:
        with self._lock:
            self._failures = 0


def build_setup_router(config: Config, *, admin_key: str, restart: Callable[[], None] | None = None,
                       needs_setup: bool = False) -> APIRouter:
    router = APIRouter()
    lockout = _Lockout()
    do_restart = restart or default_restart
    enabled = bool(admin_key)

    def authorize(supplied: str | None) -> None:
        if not enabled:
            raise HTTPException(403, "settings are disabled: set SETUP_ADMIN_KEY on the server to enable them")
        if lockout.locked():
            raise HTTPException(429, "too many failed attempts; try again in a minute")
        if not supplied or not hmac.compare_digest(supplied.encode(), admin_key.encode()):
            lockout.fail()
            raise HTTPException(401, "wrong admin key")
        lockout.ok()

    def saved_view() -> dict[str, str]:
        base = {"DATA_MODE": config.data_mode, "MARKET_API_URL": config.market_api_url,
                "MARKET_API_TOKEN": config.market_api_token, "SESSION_ID": config.session_id,
                "POLL_SECONDS": str(config.poll_seconds), "BARS_LIMIT": str(config.bars_limit)}
        return {**base, **load_overrides(config.state_dir)}

    @router.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        html = HTML_PATH.read_text(encoding="utf-8").replace("__NONCE__", nonce).replace("__ROLL__", config.roll_no)
        csp = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; connect-src 'self'; "
               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        return HTMLResponse(html, headers={"Content-Security-Policy": csp, "Cache-Control": "no-store",
                                           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})

    @router.get("/setup/state")
    def state() -> dict[str, bool]:
        return {"enabled": enabled, "needs_setup": needs_setup}

    @router.get("/setup/status")
    def status(x_admin_key: str | None = Header(default=None)) -> dict[str, object]:
        authorize(x_admin_key)
        view = saved_view()
        return {"data_mode": view["DATA_MODE"], "market_api_url": view["MARKET_API_URL"],
                "session_id": view["SESSION_ID"], "poll_seconds": view["POLL_SECONDS"],
                "bars_limit": view["BARS_LIMIT"], "token_set": bool(view["MARKET_API_TOKEN"]),
                "running_mode": config.data_mode, "needs_setup": needs_setup}

    @router.post("/setup/apply")
    def apply(body: ReplaySettings, x_admin_key: str | None = Header(default=None)) -> JSONResponse:
        authorize(x_admin_key)
        token = body.market_api_token.strip() or saved_view()["MARKET_API_TOKEN"]
        candidate = {"DATA_MODE": body.data_mode.strip().lower(), "MARKET_API_URL": body.market_api_url.strip(),
                     "MARKET_API_TOKEN": token, "SESSION_ID": body.session_id.strip()}
        if body.poll_seconds is not None:
            candidate["POLL_SECONDS"] = str(body.poll_seconds)
        if body.bars_limit is not None:
            candidate["BARS_LIMIT"] = str(body.bars_limit)
        problem = _validate(config.roll_no, candidate)
        if problem:
            raise HTTPException(422, problem)
        save_overrides(config.state_dir, candidate)
        do_restart()
        return JSONResponse({"saved": True, "restarting": True})

    return router


def _validate(roll_no: str, candidate: dict[str, str]) -> str | None:
    """Return a human-readable problem (never containing a secret value), or None when the settings are usable."""
    if any(len(v) > MAX_FIELD_LENGTH for v in candidate.values()):
        return f"values must be at most {MAX_FIELD_LENGTH} characters"
    token = candidate["MARKET_API_TOKEN"]
    if token and (any(ch.isspace() for ch in token) or not token.isprintable()):
        return "MARKET_API_TOKEN must not contain spaces or control characters"
    if candidate["SESSION_ID"] and not SESSION_ID_PATTERN.match(candidate["SESSION_ID"]):
        return "SESSION_ID may only contain letters, digits and . _ : - (max 128)"
    try:
        Config.from_env({"ROLL_NO": roll_no, **candidate})
    except ConfigError as exc:
        return str(exc)
    return None
