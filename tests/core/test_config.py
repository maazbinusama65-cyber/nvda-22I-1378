import pytest

from nvda.config import Config, ConfigError

BASE = {"ROLL_NO": "22I-0123"}
REPLAY = {**BASE, "DATA_MODE": "replay", "MARKET_API_URL": "https://api.example/", "MARKET_API_TOKEN": "tok", "SESSION_ID": "s1"}


def test_offline_defaults_need_no_credentials():
    cfg = Config.from_env(BASE)
    assert cfg.data_mode == "offline" and not cfg.is_replay
    assert cfg.poll_seconds == 5 and cfg.bars_limit == 750 and cfg.market_api_token == ""


def test_roll_no_string_preserved():
    assert Config.from_env({"ROLL_NO": " 00I-0001 "}).roll_no == "00I-0001"


def test_roll_no_required():
    with pytest.raises(ConfigError, match="ROLL_NO"):
        Config.from_env({})


@pytest.mark.parametrize("drop", ["MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"])
def test_replay_rejects_missing_credentials(drop):
    env = {k: v for k, v in REPLAY.items() if k != drop}
    with pytest.raises(ConfigError, match=drop):
        Config.from_env(env)


def test_replay_ok_and_url_normalised():
    cfg = Config.from_env(REPLAY)
    assert cfg.is_replay and cfg.market_api_url == "https://api.example"


def test_replay_url_must_be_http():
    with pytest.raises(ConfigError, match="http"):
        Config.from_env({**REPLAY, "MARKET_API_URL": "ftp://x"})


@pytest.mark.parametrize("extra", [{"DATA_MODE": "live"}, {"POLL_SECONDS": "0"}, {"POLL_SECONDS": "x"},
                                   {"BARS_LIMIT": "0"}, {"BARS_LIMIT": "1501"}, {"BARS_LIMIT": "abc"}])
def test_invalid_values(extra):
    with pytest.raises(ConfigError):
        Config.from_env({**BASE, **extra})


def test_bars_limit_bounds_ok():
    assert Config.from_env({**BASE, "BARS_LIMIT": "1500"}).bars_limit == 1500
    assert Config.from_env({**BASE, "BARS_LIMIT": "1"}).bars_limit == 1


def test_redacted_hides_token():
    assert Config.from_env(REPLAY).redacted()["market_api_token"] == "***"


def test_thresholds_not_configurable():
    cfg = Config.from_env({**BASE, "DRIFT_THRESHOLD": "9"})
    assert not hasattr(cfg, "drift_threshold")
