"""The agent's decision policy: given what it knows so far, CHOOSE the next tool.

Frozen constants live here, not in env vars (see DECISIONS D8).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from nvda.agent.assess import INSUFFICIENT_DATA, INVALID_DATA, OK

# A drift statistic this many times past its own threshold means the live inputs are so far from the
# training distribution that serving the incumbent is unsafe until a retrain lands. Below it we keep
# predicting (the retrain runs off the polling path) and only flag drift_detected.
EXTREME_DRIFT_FACTOR = 3.0

FETCH, VALIDATE, DRIFT_CHECK, RETRAIN, PREDICT, ABSTAIN, SUBMIT, RECORD, DONE = (
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "PREDICT", "ABSTAIN", "SUBMIT", "RECORD", "DONE")


@dataclass(frozen=True)
class Choice:
    tool: str
    reason: str
    abstain_code: str | None = None


def drift_is_extreme(drift: Any) -> bool:
    if drift is None or not drift.detected:
        return False
    if drift.statistic is None or not drift.threshold:
        return False
    return drift.statistic >= EXTREME_DRIFT_FACTOR * drift.threshold


def next_choice(ctx: Any) -> Choice:
    """`ctx` is the per-event context; only its facts are read here, never mutated."""
    if not ctx.fetched:
        return Choice(FETCH, "need the authoritative snapshot")
    if not ctx.validated:
        return Choice(VALIDATE, "snapshot received; check it before use")
    if not ctx.drift_checked:
        return Choice(DRIFT_CHECK, "evidence required for every processed event")
    if ctx.retrain_wanted and not ctx.retrain_requested:
        return Choice(RETRAIN, "actionable drift alert or blocked retrain awaiting labels")
    if ctx.envelope is None:
        if ctx.assessment.verdict in (INVALID_DATA, INSUFFICIENT_DATA):
            return Choice(ABSTAIN, "data unsafe", ctx.assessment.verdict)
        if drift_is_extreme(ctx.drift):
            return Choice(ABSTAIN, "extreme drift: incumbent inputs out of distribution", "DRIFT_UNSAFE")
        if ctx.model_failed:
            return Choice(ABSTAIN, "no usable model", "MODEL_UNAVAILABLE")
        assert ctx.assessment.verdict == OK
        return Choice(PREDICT, "data safe; model forecast")
    if not ctx.submitted:
        return Choice(SUBMIT, "envelope built; persist then send")
    if not ctx.recorded:
        return Choice(RECORD, "update status and evidence")
    return Choice(DONE, "event complete")
