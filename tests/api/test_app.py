import csv
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from nvda.agent.runtime import Runtime, load_plugin
from nvda.agent.source import HttpSource, OfflineSource
from nvda.api.app import create_app
from nvda.config import Config
from nvda.data.synth import generate_bars
from nvda.mock_market.transport import BASE_URL, mock_transport

from tests.agent.conftest import ROLL, SESSION, TOKEN, make_market

REQUIRED_METRICS = ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                    "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total")


def replay_cfg(tmp_path, **extra):
    return Config.from_env({"ROLL_NO": ROLL, "DATA_MODE": "replay", "MARKET_API_URL": BASE_URL, "MARKET_API_TOKEN": TOKEN,
                            "SESSION_ID": SESSION, "POLL_SECONDS": "0.05", "EVIDENCE_PATH": str(tmp_path / "ev"),
                            "STATE_DIR": str(tmp_path / "state"), **extra})


def wait_for(predicate, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def build(tmp_path, registry, market, autostart=False):
    cfg = replay_cfg(tmp_path)
    if registry is not None and not cfg.registry_dir.exists():
        shutil.copytree(registry, cfg.registry_dir)
    source = HttpSource(BASE_URL, TOKEN, transport=mock_transport(market))
    return Runtime(cfg, source=source, autostart=autostart)


def test_endpoints_before_any_event_without_model(tmp_path):
    rt = build(tmp_path, None, make_market(events=1))
    with TestClient(create_app(runtime=rt)) as client:
        assert client.get("/health").json() == {"status": "ok", "roll_no": ROLL}
        ready = client.get("/ready")
        assert ready.status_code == 503 and ready.json() == {"ready": False, "model_version": None}
        missing = client.get("/prediction/latest")
        assert missing.status_code == 404 and missing.json()["error_code"] == "NO_PREDICTION"
        body = client.get("/metrics").text
        for name in REQUIRED_METRICS:
            assert name in body, name
        assert 'nvda_predictions_total{status="PREDICTED"} 0.0' in body
        status = client.get("/agent/status").json()
        assert set(status) == {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected", "last_receipt_id"}
        assert status["last_event_id"] is None and status["drift_detected"] is None and status["model_version"] is None


def test_ready_and_status_with_model(tmp_path, trained_registry):
    rt = build(tmp_path, trained_registry, make_market(events=1))
    with TestClient(create_app(runtime=rt)) as client:
        assert client.get("/ready").json() == {"ready": True, "model_version": "nvda-v1"}
        assert client.get("/agent/status").json()["model_version"] == "nvda-v1"


def test_latest_prediction_status_and_metrics_after_events(tmp_path, trained_registry):
    market = make_market(events=2)
    rt = build(tmp_path, trained_registry, market)
    with TestClient(create_app(runtime=rt)) as client:
        for _ in range(2):
            market.release_next()
            rt.agent.poll_once()
        latest = client.get("/prediction/latest").json()
        assert latest["event_id"] == "evt-0002" and latest["status"] == "PREDICTED" and latest["roll_no"] == ROLL
        assert TOKEN not in client.get("/prediction/latest").text
        status = client.get("/agent/status").json()
        assert status["last_event_id"] == "evt-0002" and status["last_receipt_id"] and status["state"] == "IDLE"
        assert status["last_action"] == "SUBMIT" and status["drift_detected"] is False
        metrics = client.get("/metrics")
        assert metrics.headers["content-type"].startswith("text/plain")
        assert 'nvda_predictions_total{status="PREDICTED"} 2.0' in metrics.text
        assert "nvda_prediction_latency_seconds_count 2.0" in metrics.text


def test_listener_starts_automatically_and_survives_restart(tmp_path, trained_registry):
    market = make_market(events=2)
    rt = build(tmp_path, trained_registry, market, autostart=True)
    with TestClient(create_app(runtime=rt)) as client:  # entering the app starts the listener: no manual step
        market.release_next()
        assert wait_for(lambda: client.get("/prediction/latest").status_code == 200)
        first = client.get("/prediction/latest").json()
    assert len(market.predictions) == 1

    rt2 = build(tmp_path, trained_registry, market, autostart=True)  # container restart on the same volumes
    with TestClient(create_app(runtime=rt2)) as client:
        assert client.get("/prediction/latest").json() == first  # restored from disk before any poll
        market.release_next()
        assert wait_for(lambda: client.get("/prediction/latest").json()["event_id"] == "evt-0002")
    assert len(market.predictions) == 2
    assert len([r for r in market.requests if r == ("POST", "/v1/predictions")]) == 2


def test_evidence_worker_delivers_in_replay(tmp_path, trained_registry):
    market = make_market(events=1)
    rt = build(tmp_path, trained_registry, market, autostart=True)
    with TestClient(create_app(runtime=rt)):
        market.release_next()
        assert wait_for(lambda: any(e["payload"]["action"] == "DRIFT_CHECK" for e in market.evidence.values()), 15)
    assert (tmp_path / "ev" / "agent_receipts.jsonl").exists()


def test_offline_mode_uses_local_source_only(tmp_path, trained_registry):
    csv_path = tmp_path / "nvda.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "open", "high", "low", "close", "volume"])
        writer.writeheader()
        writer.writerows(generate_bars(300))
    cfg = Config.from_env({"ROLL_NO": ROLL, "DATA_MODE": "offline", "DATASET_PATH": str(csv_path), "POLL_SECONDS": "0.05",
                           "EVIDENCE_PATH": str(tmp_path / "ev"), "STATE_DIR": str(tmp_path / "state")})
    shutil.copytree(trained_registry, cfg.registry_dir)
    rt = Runtime(cfg)
    assert isinstance(rt.source, OfflineSource)
    with TestClient(create_app(runtime=rt)) as client:
        assert wait_for(lambda: client.get("/prediction/latest").status_code == 200)
        latest = client.get("/prediction/latest").json()
        assert latest["status"] == "PREDICTED" and latest["event_id"].startswith("offline-")
        assert rt.store.pending_evidence("offline") == []  # no central evidence offline


def test_offline_without_dataset_degrades_gracefully(tmp_path):
    cfg = Config.from_env({"ROLL_NO": ROLL, "DATASET_PATH": str(tmp_path / "missing.csv"), "EVIDENCE_PATH": str(tmp_path / "ev"),
                           "STATE_DIR": str(tmp_path / "state")})
    with TestClient(create_app(runtime=Runtime(cfg))) as client:
        assert client.get("/health").status_code == 200 and client.get("/ready").status_code == 503
        assert client.get("/agent/status").json()["state"] == "DISABLED"
        assert client.get("/prediction/latest").status_code == 404


def test_bootstrap_trains_first_model_when_registry_empty(tmp_path):
    csv_path = tmp_path / "nvda.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "open", "high", "low", "close", "volume"])
        writer.writeheader()
        writer.writerows(generate_bars(700))
    cfg = Config.from_env({"ROLL_NO": ROLL, "DATASET_PATH": str(csv_path), "EVIDENCE_PATH": str(tmp_path / "ev"),
                           "STATE_DIR": str(tmp_path / "state")})
    with TestClient(create_app(cfg, bootstrap=True, autostart=False)) as client:
        assert wait_for(lambda: client.get("/ready").status_code == 200, 60)
        assert client.get("/ready").json()["model_version"] == "nvda-v1"


def test_bootstrap_failure_is_contained(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("date,open,high,low,close,volume\n2020-01-01,1,1,1,1,1\n2020-01-01,2,2,2,2,2\n", encoding="utf-8")
    cfg = Config.from_env({"ROLL_NO": ROLL, "DATASET_PATH": str(bad), "EVIDENCE_PATH": str(tmp_path / "ev"),
                           "STATE_DIR": str(tmp_path / "state")})
    rt = Runtime(cfg, bootstrap=True, autostart=False)
    rt.start()
    rt._threads[0].join(10)
    assert not rt.serving.ready
    rt.stop()


def test_load_plugin_falls_back_when_missing():
    assert load_plugin("nvda.does_not_exist", "X") is None
    assert load_plugin("nvda.config", "Nope") is None


def test_main_reports_missing_credentials_clearly(monkeypatch):
    from nvda.api.__main__ import main

    monkeypatch.setenv("ROLL_NO", ROLL)
    monkeypatch.setenv("DATA_MODE", "replay")
    for var in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert "MARKET_API_URL" in str(exc.value) and "MARKET_API_TOKEN" in str(exc.value)


def test_app_from_env_builds_app(monkeypatch, tmp_path):
    from nvda.api.app import app_from_env

    monkeypatch.setenv("ROLL_NO", ROLL)
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("DATASET_PATH", str(tmp_path / "none.csv"))
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "s"))
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "e"))
    assert app_from_env().title == "NVDA Market Intelligence"
