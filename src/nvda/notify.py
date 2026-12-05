"""Best-effort Slack alerts posted from the app (used where Alertmanager is not deployed, e.g. Render).

Never raises and never logs the token: a failed alert must not affect predictions or submissions.
"""
from __future__ import annotations

import logging
import threading
from typing import Mapping, Protocol

import httpx

log = logging.getLogger(__name__)
POST_URL = "https://slack.com/api/chat.postMessage"
TIMEOUT_SECONDS = 5.0


class Notifier(Protocol):
    def notify(self, kind: str, text: str) -> bool: ...


class NullNotifier:
    def notify(self, kind: str, text: str) -> bool:  # noqa: ARG002
        return False


class SlackNotifier:
    def __init__(self, token: str, channel: str, *, transport: httpx.BaseTransport | None = None,
                 background: bool = True) -> None:
        self._token, self._channel, self._transport, self._background = token, channel, transport, background

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Notifier:
        token, channel = (env.get("SLACK_BOT_TOKEN") or "").strip(), (env.get("SLACK_CHANNEL") or "").strip()
        return cls(token, channel) if token and channel else NullNotifier()

    def notify(self, kind: str, text: str) -> bool:
        if self._background:
            threading.Thread(target=self._post, args=(kind, text), name="slack-notify", daemon=True).start()
            return True
        return self._post(kind, text)

    def _post(self, kind: str, text: str) -> bool:
        try:
            with httpx.Client(transport=self._transport, timeout=TIMEOUT_SECONDS) as client:
                reply = client.post(POST_URL, headers={"Authorization": f"Bearer {self._token}"},
                                    json={"channel": self._channel, "text": f"[NVDA {kind}] {text}"})
            body = reply.json() if reply.content else {}
            if reply.status_code == 200 and body.get("ok"):
                return True
            log.warning("slack notify %s refused: %s", kind, body.get("error") or f"HTTP {reply.status_code}")
        except Exception as exc:  # noqa: BLE001 - alerts are best effort; keep the token out of the message
            log.warning("slack notify %s failed: %s", kind, type(exc).__name__)
        return False
