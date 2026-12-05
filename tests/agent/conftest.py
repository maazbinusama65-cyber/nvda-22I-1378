import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from nvda.agent.agent import Agent
from nvda.agent.logs import EvidenceLogs
from nvda.agent.serving import SERVING_CANDIDATE, ServingProvider
from nvda.agent.source import HttpSource
from nvda.agent.store import Store
from nvda.config import Config
from nvda.features import FEATURE_COLUMNS, make_dataset
from nvda.metrics import Metrics
from nvda.mock_market.market import MockMarket, Scenario
from nvda.mock_market.scenarios import build_bars
from nvda.mock_market.transport import BASE_URL, mock_transport
from nvda.model.candidates import candidates
from nvda.model.registry import ModelRegistry

TOKEN, ROLL, SESSION = "tok", "22I-0000", "mock-session"


class SimulatedCrash(BaseException):
    """Stands in for the process dying: not an Exception, so nothing in the agent may swallow it."""


@pytest.fixture(scope="session")
def trained_registry(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("trained") / "registry"
    bars = build_bars(warmup_rows=200, n_events=8)[:200]
    ds = make_dataset(bars)
    registry = ModelRegistry(root)
    model = candidates()[SERVING_CANDIDATE][1]().fit(ds.X, ds.y)
    registry.add_version("nvda-v1", model, trained_through=str(ds.label_dates.max()), data_sha256="0" * 64,
                         feature_columns=list(FEATURE_COLUMNS))
    registry.promote("nvda-v1", {"decision": {}})
    return root


@dataclass
class Stack:
    agent: Agent
    store: Store
    logs: EvidenceLogs
    metrics: Metrics
    serving: ServingProvider
    market: MockMarket
    source: object
    cfg: Config
    sleeps: list


def make_market(*, warmup=200, events=4, scenario=None, shift_after=None, window=90.0, clock=None) -> MockMarket:
    bars = build_bars(warmup_rows=warmup, n_events=events, shift_after=shift_after)
    return MockMarket(bars, warmup_rows=warmup, n_events=events, roll_no=ROLL, token=TOKEN, session_id=SESSION,
                      scenario=scenario or Scenario(), event_window_seconds=window, clock=clock)


def make_stack(tmp_path: Path, market: MockMarket, registry_src: Path | None, *, drift=None, retrainer=None, source=None,
               central=True, wrap=None, now=None) -> Stack:
    cfg = Config.from_env({"ROLL_NO": ROLL, "DATA_MODE": "replay", "MARKET_API_URL": BASE_URL, "MARKET_API_TOKEN": TOKEN,
                           "SESSION_ID": SESSION, "POLL_SECONDS": "1", "EVIDENCE_PATH": str(tmp_path / "evidence"),
                           "STATE_DIR": str(tmp_path / "state")})
    reg_dir = cfg.registry_dir
    if registry_src is not None and not reg_dir.exists():
        shutil.copytree(registry_src, reg_dir)
    store = Store(cfg.db_path)
    logs = EvidenceLogs(cfg.evidence_path, cfg.roll_no, cfg.session_id)
    metrics = Metrics()
    serving = ServingProvider(ModelRegistry(reg_dir), Path(cfg.state_dir) / "fallback")
    serving.reload()
    src = source or HttpSource(BASE_URL, TOKEN, transport=mock_transport(market))
    if wrap:
        src = wrap(src)
    sleeps: list = []
    kwargs = {"now": now} if now else {}
    agent = Agent(cfg, src, store, logs, serving, metrics, drift_checker=drift, retrainer=retrainer, central_evidence=central,
                  sleep=sleeps.append, async_retrain=False, **kwargs)
    return Stack(agent, store, logs, metrics, serving, market, src, cfg, sleeps)


def run_events(stack: Stack, n: int) -> None:
    """Release n events, polling each one (twice, to exercise duplicate polls)."""
    for _ in range(n):
        stack.market.release_next()
        stack.agent.poll_once()
        stack.agent.poll_once()


def counter(metrics: Metrics, name: str, **labels) -> float:
    return metrics.registry.get_sample_value(name, labels or None) or 0.0


def utc(y=2026, m=1, d=1):
    return datetime(y, m, d, tzinfo=timezone.utc)
