"""Promotion gate. Thresholds are frozen in code and justified in DECISIONS.md (D7)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class GateConfig:
    holdout_rows: int = 120  # most recent labelled rows, never used to fit the candidate under test
    min_train_rows: int = 250  # fewer rows than this before the holdout: do not train at all
    min_eval_rows: int = 100  # fewer scored rows than this: no decision is trustworthy
    min_improvement: float = 0.0005  # candidate must beat the incumbent's Brier by at least this
    max_baseline_excess: float = 0.0  # candidate must not be worse than the grader baseline


FROZEN_GATE = GateConfig()


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    reasons: tuple[str, ...]
    criteria: dict[str, Any]
    measured: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "promote": self.promote,
            "reasons": list(self.reasons),
            "criteria": self.criteria,
            "measured": self.measured,
        }


def evaluate_gate(measured: Mapping[str, Any], config: GateConfig = FROZEN_GATE) -> GateDecision:
    """Decide from Brier scores measured on one shared, chronologically later holdout.

    `incumbent_brier` is None when nothing is serving yet; the first model then only has to
    avoid being worse than the grader baseline.
    """
    candidate = measured["candidate_brier"]
    incumbent = measured.get("incumbent_brier")
    baseline = measured["baseline_brier"]

    reasons: list[str] = []
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (candidate, baseline)):
        reasons.append("NON_FINITE")
    else:
        if measured["n_eval"] < config.min_eval_rows:
            reasons.append("TOO_FEW_EVAL_ROWS")
        if incumbent is not None and incumbent - candidate < config.min_improvement:
            reasons.append("NO_IMPROVEMENT")
        if candidate - baseline > config.max_baseline_excess:
            reasons.append("WORSE_THAN_BASELINE")

    return GateDecision(
        promote=not reasons,
        reasons=tuple(reasons) or ("PASSED",),
        criteria=asdict(config),
        measured=dict(measured),
    )
