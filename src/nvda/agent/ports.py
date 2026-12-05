"""Shared contract between the agent (Phase 4) and drift/retraining (Phase 5).

Names and signatures are frozen: Phase 5 implements these protocols and the agent takes them by
injection. The defaults here never detect drift and never retrain.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

Bar = Mapping[str, Any]


@dataclass(frozen=True)
class MaturedPrediction:
    """A past prediction whose outcome is now known (target bar has been released)."""

    as_of: str
    target_date: str
    probability_up: float
    outcome_up: int


@dataclass(frozen=True)
class DriftResult:
    detected: bool
    statistic: float | None
    threshold: float | None
    window: str
    kind: str  # "feature" | "performance" | "none"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrainOutcome:
    outcome: str  # promoted | rejected | blocked | failed
    reasons: tuple[str, ...] = ()
    version: str | None = None


@runtime_checkable
class DriftChecker(Protocol):
    def check(self, bars: Sequence[Bar], matured: Sequence[MaturedPrediction]) -> DriftResult: ...


@runtime_checkable
class Retrainer(Protocol):
    def request(self, *, trigger_evidence_id: str, bars: Sequence[Bar]) -> RetrainOutcome: ...


class NoDriftChecker:
    """Default: never reports drift."""

    def check(self, bars: Sequence[Bar], matured: Sequence[MaturedPrediction]) -> DriftResult:
        return DriftResult(detected=False, statistic=None, threshold=None, window="none", kind="none", details={})


class NoRetrainer:
    """Default: records that retraining is not available."""

    def request(self, *, trigger_evidence_id: str, bars: Sequence[Bar]) -> RetrainOutcome:
        return RetrainOutcome(outcome="blocked", reasons=("NO_RETRAINER_CONFIGURED",), version=None)
