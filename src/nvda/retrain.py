"""Drift-triggered automatic retraining with a quality gate and the incumbent as fallback.

`RetrainController` owns one training worker thread, so the agent's polling loop never waits for
training and keeps serving whatever the registry currently points at. All decisions (gate,
promote/reject/BLOCKED, MLflow) are made by ``run_training_cycle``; this module adds the trigger
policy (one retrain per alert episode, auto-resume when blocked) and delivery evidence.
"""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from nvda.agent.ports import DriftResult, RetrainOutcome
from nvda.data.snapshot import canonical_sha256
from nvda.data.validate import Bar
from nvda.features import make_dataset
from nvda.model.gate import FROZEN_GATE, GateConfig
from nvda.model.lifecycle import CycleResult, run_training_cycle
from nvda.model.registry import ModelRegistry

log = logging.getLogger(__name__)

DEFAULT_FACTORY = "shrunk_c0.01_l0.25"  # the serving candidate chosen in D6
RETRAIN_LOG = "retrains.jsonl"  # append-only evidence next to promotions.jsonl


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RetrainController:
    """Implements the `Retrainer` port plus the alert-episode policy around it."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        tracking_uri: str,
        experiment: str = "nvda-retrain",
        factory_name: str = DEFAULT_FACTORY,
        gate: GateConfig = FROZEN_GATE,
        dvc_md5: str | None = None,
        train_fn: Callable[..., CycleResult] = run_training_cycle,
    ) -> None:
        self._registry = registry
        self._tracking_uri = tracking_uri
        self._experiment = experiment
        self._factory_name = factory_name
        self._gate = gate
        self._dvc_md5 = dvc_md5
        self._train_fn = train_fn
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retrain")
        self._lock = threading.Lock()
        self._inflight: Future[RetrainOutcome] | None = None
        self._finished: dict[str, RetrainOutcome] = {}  # evidence id -> final (non-blocked) outcome
        self._alert_active = False
        self._blocked_evidence_id: str | None = None
        self._records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ port

    def request(self, *, trigger_evidence_id: str, bars: Sequence[Bar]) -> RetrainOutcome:
        """Blocking form of the port: returns the final outcome. Call it off the polling thread,
        or use :meth:`start` / :meth:`handle_drift`, which return immediately."""
        with self._lock:
            if self._blocked_evidence_id == trigger_evidence_id and not self._enough_data(bars):
                # The agent re-asks on every event while blocked; answer without a new BLOCKED record.
                return RetrainOutcome("blocked", ("INSUFFICIENT_TRAIN_ROWS",), None)
        return self.start(trigger_evidence_id=trigger_evidence_id, bars=bars).result()

    # ---------------------------------------------------------------- policy

    def start(self, *, trigger_evidence_id: str, bars: Sequence[Bar]) -> Future[RetrainOutcome]:
        """Begin a retrain in the background. Repeats of the same evidence id, or a call while a
        retrain is already running, return the existing result instead of training again."""
        with self._lock:
            return self._submit_locked(trigger_evidence_id, bars, resumed=False)

    def handle_drift(
        self, result: DriftResult, *, evidence_id: str, bars: Sequence[Bar]
    ) -> Future[RetrainOutcome] | None:
        """Call on every poll with the latest drift verdict.

        A detected alert starts a retrain only when it is new (the previous poll was quiet, or this
        is the first). While the same alert persists nothing new starts, but a blocked attempt is
        resumed as soon as enough labelled data exists.
        """
        with self._lock:
            new_alert = result.detected and not self._alert_active
            self._alert_active = result.detected
            if new_alert:
                return self._submit_locked(evidence_id, bars, resumed=False)
            return self._resume_locked(bars)

    def resume_if_ready(self, bars: Sequence[Bar]) -> Future[RetrainOutcome] | None:
        with self._lock:
            return self._resume_locked(bars)

    # -------------------------------------------------------------- insight

    @property
    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records)

    @property
    def blocked_evidence_id(self) -> str | None:
        with self._lock:
            return self._blocked_evidence_id

    def is_training(self) -> bool:
        with self._lock:
            return self._inflight is not None and not self._inflight.done()

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)

    # ------------------------------------------------------------- internals

    def _enough_data(self, bars: Sequence[Bar]) -> bool:
        try:
            rows = len(make_dataset(bars).X)
        except Exception:  # noqa: BLE001 - unusable data is simply "not enough"
            return False
        return rows - self._gate.holdout_rows >= self._gate.min_train_rows

    def _resume_locked(self, bars: Sequence[Bar]) -> Future[RetrainOutcome] | None:
        evidence_id = self._blocked_evidence_id
        if evidence_id is None or not self._enough_data(bars):
            return None
        if self._inflight is not None and not self._inflight.done():
            return self._inflight
        return self._submit_locked(evidence_id, bars, resumed=True)

    def _submit_locked(self, evidence_id: str, bars: Sequence[Bar], *, resumed: bool) -> Future[RetrainOutcome]:
        if self._inflight is not None and not self._inflight.done():
            return self._inflight
        if evidence_id in self._finished and not resumed:
            done: Future[RetrainOutcome] = Future()
            done.set_result(self._finished[evidence_id])
            return done
        resumed = resumed or evidence_id == self._blocked_evidence_id
        snapshot = [dict(b) for b in bars]  # the caller keeps mutating its list; train on a frozen copy
        self._inflight = self._pool.submit(self._run, evidence_id, snapshot, resumed)
        return self._inflight

    def _run(self, evidence_id: str, bars: list[Bar], resumed: bool) -> RetrainOutcome:
        started = _utc_now()
        incumbent_before = (self._registry.current() or {}).get("version")
        record: dict[str, Any] = {
            "trigger_evidence_id": evidence_id,
            "resumed_after_block": resumed,
            "started_utc": started,
            "incumbent_version_before": incumbent_before,
            "factory": self._factory_name,
            "n_bars": len(bars),
            "last_bar": bars[-1]["date"] if bars else None,
            "dvc_md5": self._dvc_md5,
        }
        try:
            record["data_sha256"] = canonical_sha256(bars)
            cycle = self._train_fn(
                bars,
                registry=self._registry,
                factory_name=self._factory_name,
                tracking_uri=self._tracking_uri,
                experiment=self._experiment,
                gate=self._gate,
                dvc_md5=self._dvc_md5,
                trigger=f"drift:{evidence_id}",
            )
        except Exception as error:  # noqa: BLE001 - a failed run must be reported, never swallowed
            log.exception("retrain failed for %s", evidence_id)
            outcome = RetrainOutcome("failed", (f"{type(error).__name__}: {error}",), None)
            record["error"] = f"{type(error).__name__}: {error}"
        else:
            outcome = RetrainOutcome(cycle.decision, cycle.reasons, cycle.version)
            measured = cycle.measured
            record.update(
                mlflow_run_id=cycle.mlflow_run_id,
                label_cutoff=measured.get("train_cutoff"),
                candidate_brier=measured.get("candidate_brier"),
                incumbent_brier=measured.get("incumbent_brier"),
                baseline_brier=measured.get("baseline_brier"),
                n_eval=measured.get("n_eval"),
                gate_measured=measured,
            )
        serving_after = (self._registry.current() or {}).get("version")
        record.update(
            outcome=outcome.outcome,
            reasons=list(outcome.reasons),
            candidate_version=outcome.version,
            deployed=outcome.outcome == "promoted",
            serving_version_after=serving_after,
            finished_utc=_utc_now(),
        )
        self._finish(evidence_id, outcome, record)
        return outcome

    def _finish(self, evidence_id: str, outcome: RetrainOutcome, record: dict[str, Any]) -> None:
        with self._lock:
            if outcome.outcome == "blocked":
                self._blocked_evidence_id = evidence_id  # auto-resume once enough labels exist
            else:
                self._blocked_evidence_id = None
                self._finished[evidence_id] = outcome
            self._records.append(record)
        self._append_log(record)

    def _append_log(self, record: dict[str, Any]) -> None:
        path: Path = self._registry.root / RETRAIN_LOG
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        except OSError:
            log.exception("could not write retrain evidence to %s", path)
