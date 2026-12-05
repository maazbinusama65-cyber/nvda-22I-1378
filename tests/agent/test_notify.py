import json
import logging

import httpx

from nvda.notify import NullNotifier, SlackNotifier

TOKEN = "xoxb-test-token-should-never-leak"


def make(handler, channel="#alerts"):
    return SlackNotifier(TOKEN, channel, transport=httpx.MockTransport(handler), background=False)


def test_posts_to_chat_postmessage_with_bearer_and_channel():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"], seen["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    assert make(handler).notify("drift", "NVDA drift detected") is True
    assert seen["url"] == "https://slack.com/api/chat.postMessage" and seen["auth"] == f"Bearer {TOKEN}"
    assert seen["body"]["channel"] == "#alerts" and "NVDA drift detected" in seen["body"]["text"]


def test_slack_error_reply_returns_false_and_never_raises_or_logs_the_token(caplog):
    caplog.set_level(logging.DEBUG)
    assert make(lambda r: httpx.Response(200, json={"ok": False, "error": "not_in_channel"})).notify("x", "hi") is False
    assert "not_in_channel" in caplog.text and TOKEN not in caplog.text


def test_network_failure_is_swallowed(caplog):
    def boom(request):
        raise httpx.ConnectError(f"cannot reach slack with {TOKEN}")

    caplog.set_level(logging.DEBUG)
    assert make(boom).notify("x", "hi") is False
    assert TOKEN not in caplog.text


def test_from_env_requires_token_and_channel():
    assert isinstance(SlackNotifier.from_env({}), NullNotifier)
    assert isinstance(SlackNotifier.from_env({"SLACK_BOT_TOKEN": TOKEN}), NullNotifier)
    assert isinstance(SlackNotifier.from_env({"SLACK_BOT_TOKEN": TOKEN, "SLACK_CHANNEL": "#c"}), SlackNotifier)
    assert NullNotifier().notify("x", "y") is False
