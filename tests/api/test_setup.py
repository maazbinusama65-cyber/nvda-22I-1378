"""Instructor settings popup: admin-key gated, validated, persisted to the state volume, never leaks the token."""
import json

import pytest
from fastapi.testclient import TestClient

from nvda.agent.runtime import Runtime
from nvda.api.app import create_app
from nvda.config import Config
from nvda.overrides import ALLOWED_KEYS, effective_env, load_overrides, overrides_path, save_overrides

ADMIN = "correct-horse-battery"
NEW_TOKEN = "instructor-secret-token-123"
GOOD = {"data_mode": "replay", "market_api_url": "https://market.example.edu", "market_api_token": NEW_TOKEN,
        "session_id": "sess-42", "poll_seconds": 5, "bars_limit": 750}


def make_client(tmp_path, *, admin=ADMIN, needs_setup=False, restarts=None):
    cfg = Config.from_env({"ROLL_NO": "22I-1378", "DATA_MODE": "offline", "DATASET_PATH": str(tmp_path / "none.csv"),
                           "STATE_DIR": str(tmp_path / "state"), "EVIDENCE_PATH": str(tmp_path / "ev")})
    rt = Runtime(cfg, autostart=False)
    restarts = restarts if restarts is not None else []
    app = create_app(runtime=rt, setup_admin_key=admin, restart=lambda: restarts.append(1), needs_setup=needs_setup)
    return TestClient(app), cfg, restarts


def apply(client, body=None, key=ADMIN):
    return client.post("/setup/apply", json=body or GOOD, headers={"X-Admin-Key": key} if key is not None else {})


def test_home_page_has_popup_and_strict_csp_and_no_secrets(tmp_path):
    client, _, _ = make_client(tmp_path)
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "<dialog" in page.text and "MARKET_API_TOKEN" in page.text
    csp = page.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp and "unsafe-inline" not in csp
    assert page.headers["cache-control"] == "no-store" and page.headers["x-content-type-options"] == "nosniff"
    assert ADMIN not in page.text


def test_public_state_only_exposes_enabled_and_needs_setup(tmp_path):
    client, _, _ = make_client(tmp_path, needs_setup=True)
    assert client.get("/setup/state").json() == {"enabled": True, "needs_setup": True}


def test_disabled_without_admin_key(tmp_path):
    client, cfg, restarts = make_client(tmp_path, admin="")
    assert client.get("/setup/state").json()["enabled"] is False
    assert apply(client, key="anything").status_code == 403
    assert not overrides_path(cfg.state_dir).exists() and restarts == []


def test_wrong_or_missing_key_is_rejected_and_writes_nothing(tmp_path):
    client, cfg, restarts = make_client(tmp_path)
    assert apply(client, key="wrong").status_code == 401
    assert apply(client, key=None).status_code == 401
    assert not overrides_path(cfg.state_dir).exists() and restarts == []


def test_valid_apply_persists_and_requests_restart_without_echoing_token(tmp_path):
    client, cfg, restarts = make_client(tmp_path)
    res = apply(client)
    assert res.status_code == 200 and res.json() == {"saved": True, "restarting": True}
    assert NEW_TOKEN not in res.text and restarts == [1]
    stored = json.loads(overrides_path(cfg.state_dir).read_text())
    assert stored["DATA_MODE"] == "replay" and stored["MARKET_API_TOKEN"] == NEW_TOKEN and stored["SESSION_ID"] == "sess-42"
    merged = Config.from_env({"ROLL_NO": "22I-1378", **effective_env({"STATE_DIR": cfg.state_dir})})
    assert merged.is_replay and merged.market_api_url == "https://market.example.edu"


def test_invalid_input_is_422_and_nothing_is_saved(tmp_path):
    client, cfg, restarts = make_client(tmp_path)
    bad = {**GOOD, "session_id": ""}
    res = apply(client, bad)
    assert res.status_code == 422 and "SESSION_ID" in res.json()["detail"] and NEW_TOKEN not in res.text
    assert apply(client, {**GOOD, "market_api_url": "ftp://x"}).status_code == 422
    assert apply(client, {**GOOD, "bars_limit": 0}).status_code == 422
    assert apply(client, {**GOOD, "session_id": "a b\nc"}).status_code == 422
    assert not overrides_path(cfg.state_dir).exists() and restarts == []


def test_blank_token_keeps_the_existing_one(tmp_path):
    client, cfg, _ = make_client(tmp_path)
    assert apply(client).status_code == 200
    assert apply(client, {**GOOD, "market_api_token": "", "session_id": "sess-43"}).status_code == 200
    stored = load_overrides(cfg.state_dir)
    assert stored["MARKET_API_TOKEN"] == NEW_TOKEN and stored["SESSION_ID"] == "sess-43"


def test_blank_token_with_no_existing_one_is_rejected_in_replay(tmp_path):
    client, _, _ = make_client(tmp_path)
    res = apply(client, {**GOOD, "market_api_token": ""})
    assert res.status_code == 422 and "MARKET_API_TOKEN" in res.json()["detail"]


def test_status_requires_key_and_never_returns_the_token(tmp_path):
    client, _, _ = make_client(tmp_path)
    assert client.get("/setup/status").status_code == 401
    apply(client)
    res = client.get("/setup/status", headers={"X-Admin-Key": ADMIN})
    body = res.json()
    assert res.status_code == 200 and body["token_set"] is True and body["session_id"] == "sess-42"
    assert NEW_TOKEN not in res.text and "market_api_token" not in body


def test_repeated_failures_lock_out_even_the_right_key(tmp_path):
    client, cfg, restarts = make_client(tmp_path)
    for _ in range(5):
        assert apply(client, key="nope").status_code == 401
    assert apply(client, key=ADMIN).status_code == 429
    assert not overrides_path(cfg.state_dir).exists() and restarts == []


def test_overrides_win_over_environment_and_unknown_keys_are_rejected(tmp_path):
    save_overrides(tmp_path, {"SESSION_ID": "from-file"})
    assert effective_env({"STATE_DIR": str(tmp_path), "SESSION_ID": "from-env"})["SESSION_ID"] == "from-file"
    with pytest.raises(ValueError):
        save_overrides(tmp_path, {"ROLL_NO": "x"})
    assert "ROLL_NO" not in ALLOWED_KEYS and "SLACK_BOT_TOKEN" not in ALLOWED_KEYS


def test_corrupt_overrides_file_is_ignored_not_fatal(tmp_path):
    overrides_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    overrides_path(tmp_path).write_text("{not json")
    assert load_overrides(tmp_path) == {}


def test_incomplete_replay_starts_in_setup_mode_only_when_popup_is_enabled(tmp_path):
    from nvda.api.__main__ import resolve_config

    env = {"ROLL_NO": "22I-1378", "DATA_MODE": "replay", "STATE_DIR": str(tmp_path / "state")}
    with pytest.raises(Exception):
        resolve_config(env)  # popup disabled: fail fast, as before
    cfg, needs_setup = resolve_config({**env, "SETUP_ADMIN_KEY": ADMIN})
    assert needs_setup is True and cfg.data_mode == "offline"
    cfg, needs_setup = resolve_config({**env, "MARKET_API_URL": "https://m.example.edu", "MARKET_API_TOKEN": "t",
                                       "SESSION_ID": "s", "SETUP_ADMIN_KEY": ADMIN})
    assert needs_setup is False and cfg.is_replay
