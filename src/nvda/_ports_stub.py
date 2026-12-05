"""Local copy of the Phase 4 port shapes (src/nvda/agent/ports.py) until that module lands on main.

Shapes are identical to the shared contract; switch the imports to ``nvda.agent.ports`` after rebasing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from nvda.data.validate import Bar


@dataclass(frozen=True)
class MaturedPrediction:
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


class DriftChecker(Protocol):
    def check(self, bars: Sequence[Bar], matured: Sequence[MaturedPrediction]) -> DriftResult: ...


class Retrainer(Protocol):
    def request(self, *, trigger_evidence_id: str, bars: Sequence[Bar]) -> RetrainOutcome: ...
