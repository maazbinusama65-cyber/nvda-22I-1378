import pytest

from secret_patterns import find_secrets, redact

# Built at runtime so this file itself never contains a token-shaped literal.
SLACK_BOT = "xox" + "b-" + "1234567890-abcdefghijklmnop"
SLACK_APP = "xap" + "p-1-A0123456789-0123456789-abcdef0123456789"
HOOK = "https://hooks." + "slack.com/services/T000/B000/abcdefghijkl"
BEARER = "Authorization: Bearer " + "abcdef0123456789abcdef"


@pytest.mark.parametrize("secret", [SLACK_BOT, SLACK_APP, HOOK, BEARER,
                                    "MARKET_API_TOKEN" + "=abcdef0123456789zz"])
def test_detects_secret_shapes(secret):
    assert find_secrets(f"x {secret} y"), secret


@pytest.mark.parametrize("text", [
    "MARKET_API_TOKEN=            # individual private token",
    "SLACK_WEBHOOK_URL=",
    "Authorization: Bearer <token>",
    "type: Bearer" + chr(10) + "            credentials_file: /run/secrets-rendered/slack",
    "use the xoxb- prefix for bot tokens",
    "plain prose about tokens",
])
def test_ignores_placeholders(text):
    assert find_secrets(text) == []


def test_redact_removes_value_but_keeps_context():
    out = redact(f"token {SLACK_BOT} end")
    assert SLACK_BOT not in out and "REDACTED" in out and out.endswith("end")
    assert find_secrets(out) == []
