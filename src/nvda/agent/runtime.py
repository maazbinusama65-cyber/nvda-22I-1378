"""Wires config -> source -> agent -> background threads. The listener starts automatically with the app."""
from __future__ import annotations

import importlib
import logging
import os
import threading
from pathlib import Path
from typing import Any

from nvda.agent.agent import Agent
from nvda.agent.evidence import EvidenceWorker
from nvda.agent.logs import EvidenceLogs
from nvda.agent.ports import DriftChecker, NoDriftChecker, NoRetrainer, Retrainer
from nvda.agent.serving import SERVING_CANDIDATE, ServingProvider
from nvda.agent.source import HttpSource, MarketSource, OfflineSource
from nvda.agent.store import Store
from nvda.config import Config
from nvda.data.loader import load_clean_csv
from nvda.metrics import Metrics
from nvda.notify import SlackNotifier
from nvda.model.registry import ModelRegistry

log = logging.getLogger(__name__)
FINISHED_RECHECK_SECONDS = 30.0


def load_plugin(module: str, factory: str, *args: Any, **kwargs: Any) -> Any | None:
    """Phase 5 modules are optional at import time; absence falls back to the safe defaults."""
    try:
        return getattr(importlib.import_module(module), factory)(*args, **kwargs)
    except (ImportError, AttributeError):
        return None


def build_source(cfg: Config) -> MarketSource | None:
    if cfg.is_replay:
        return HttpSource(cfg.market_api_url, cfg.market_api_token)
    result = load_clean_csv(cfg.dataset_path) if Path(cfg.dataset_path).is_file() else None
    if result is None or not result.clean:
        log.error("offline dataset unusable at %s; the agent will not start", cfg.dataset_path)
        return None
    return OfflineSource(result.clean, cfg.session_id, cfg.poll_seconds)


class Runtime:
    def __init__(self, cfg: Config, *, metrics: Metrics | None = None, source: MarketSource | None = None,
                 drift_checker: DriftChecker | None = None, retrainer: Retrainer | None = None,
                 bootstrap: bool = False, autostart: bool = True) -> None:
        self.cfg = cfg
        self.metrics = metrics or Metrics()
        self.store = Store(cfg.db_path)
        session = cfg.session_id or "offline"
        self.logs = EvidenceLogs(cfg.evidence_path, cfg.roll_no, session)
        self.registry = ModelRegistry(cfg.registry_dir)
        self.serving = ServingProvider(self.registry, Path(cfg.state_dir) / "fallback")
        self.serving.reload()
        self.source = source or build_source(cfg)
        tracking = (Path(cfg.state_dir) / "mlruns").resolve().as_uri()
        self.drift_checker = drift_checker or load_plugin("nvda.drift", "DriftDetector") or NoDriftChecker()
        self.retrainer = retrainer or load_plugin("nvda.retrain", "RetrainController", self.registry, tracking_uri=tracking) \
            or NoRetrainer()
        self.agent: Agent | None = None
        if self.source is not None:
            self.agent = Agent(cfg, self.source, self.store, self.logs, self.serving, self.metrics,
                               drift_checker=self.drift_checker, retrainer=self.retrainer, central_evidence=cfg.is_replay,
                               notifier=SlackNotifier.from_env(os.environ))
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._bootstrap, self._autostart = bootstrap, autostart

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._bootstrap and not self.serving.ready:
            self._spawn("bootstrap", self._bootstrap_model)
        if self.agent is None or not self._autostart:
            return
        self._spawn("agent-listener", self._listen)
        if self.cfg.is_replay:
            worker = EvidenceWorker(self.source, self.store, self.logs, cutoff=lambda: self.agent.evidence_cutoff)
            self._spawn("evidence-worker", lambda: worker.run(self._stop))

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5)
        if self.agent is not None:
            try:
                self.agent.wait_retrain(timeout=1)
            except Exception:  # noqa: BLE001
                pass
        self.store.close()

    def _spawn(self, name: str, target: Any) -> None:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    # -------------------------------------------------------------------- loops

    def _listen(self) -> None:
        assert self.agent is not None
        while not self._stop.is_set():
            result = self.agent.poll_once()
            # After FINISHED no new prediction is made; keep a slow poll only to refresh the evidence cutoff.
            self._stop.wait(FINISHED_RECHECK_SECONDS if result.finished else result.sleep)

    def _bootstrap_model(self) -> None:
        """Fresh state volume: train the first model from the development CSV (off the request path)."""
        try:
            from nvda.model.lifecycle import run_training_cycle

            data = load_clean_csv(self.cfg.dataset_path)
            if not data.ok:
                log.error("bootstrap skipped: dataset has validation errors")
                return
            run_training_cycle(data.clean, registry=self.registry, factory_name=SERVING_CANDIDATE,
                               tracking_uri=(Path(self.cfg.state_dir) / "mlruns").resolve().as_uri(),
                               experiment="nvda-direction", trigger="bootstrap")
            self.serving.reload()
        except Exception:  # noqa: BLE001
            log.exception("bootstrap training failed")
