import dataclasses

import pytest

from nvda.agent.ports import (
    DriftChecker, DriftResult, MaturedPrediction, NoDriftChecker, NoRetrainer, RetrainOutcome, Retrainer,
)


def test_dataclasses_are_frozen():
    m = MaturedPrediction("2025-01-02", "2025-01-03", 0.5, 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.as_of = "x"  # type: ignore[misc]
    assert dataclasses.is_dataclass(DriftResult) and dataclasses.is_dataclass(RetrainOutcome)


def test_defaults_satisfy_protocols():
    assert isinstance(NoDriftChecker(), DriftChecker)
    assert isinstance(NoRetrainer(), Retrainer)
    r = NoDriftChecker().check([], [])
    assert r.detected is False and r.kind == "none"
    out = NoRetrainer().request(trigger_evidence_id="e1", bars=[])
    assert out.outcome == "blocked" and out.version is None
