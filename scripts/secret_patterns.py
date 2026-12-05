"""Secret-shaped string detection shared by export_evidence.py and verify_submission.py."""
from __future__ import annotations

import re

_TOKEN_CHARS = r"[A-Za-z0-9_\-./+=]"

PATTERNS: dict[str, re.Pattern[str]] = {
    "slack-token": re.compile(r"xox[bpasr]-[A-Za-z0-9-]{10,}"),
    "slack-app-token": re.compile(r"xapp-\d-[A-Za-z0-9-]{10,}"),
    "slack-webhook": re.compile(r"hooks\.slack\.com/(?:services|workflows)/[A-Za-z0-9/_-]{8,}"),
    "bearer-token": re.compile(r"(?i)\bbearer[ \t]+" + _TOKEN_CHARS + r"{16,}"),
    "secret-assignment": re.compile(
        r"(?i)\b[A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|API_KEY|WEBHOOK_URL)\b\s*[=:]\s*[\"']?"
        r"(?![<$\{#])" + _TOKEN_CHARS + r"{12,}"
    ),
}


def find_secrets(text: str) -> list[tuple[str, str]]:
    """Return (pattern_name, matched_text) for every secret-shaped match."""
    return [(name, m.group(0)) for name, pattern in PATTERNS.items() for m in pattern.finditer(text)]


def redact(text: str) -> str:
    """Replace secret-shaped values, keeping surrounding context."""
    for name, pattern in PATTERNS.items():
        text = pattern.sub(f"[REDACTED:{name}]", text)
    return text
