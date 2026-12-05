"""Frozen promotion-gate criteria (Phase 3)."""
import math

import pytest

from nvda.model.gate import FROZEN_GATE, GateConfig, evaluate_gate


def metrics(candidate, incumbent, baseline, n=120):
    return {"candidate_brier": candidate, "incumbent_brier": incumbent, "baseline_brier": baseline, "n_eval": n}


def test_frozen_thresholds_are_the_documented_values():
    assert FROZEN_GATE.min_eval_rows == 100
    assert FROZEN_GATE.min_improvement == 0.0005
    assert FROZEN_GATE.max_baseline_excess == 0.0
    assert FROZEN_GATE.holdout_rows == 120
    assert FROZEN_GATE.min_train_rows == 250


def test_promotes_when_candidate_clearly_beats_incumbent_and_baseline():
    decision = evaluate_gate(metrics(0.2400, 0.2500, 0.2510))

    assert decision.promote
    assert decision.reasons == ("PASSED",)


def test_rejects_insufficient_improvement_over_incumbent():
    decision = evaluate_gate(metrics(0.2497, 0.2500, 0.2510))  # 0.0003 < 0.0005

    assert not decision.promote
    assert "NO_IMPROVEMENT" in decision.reasons


def test_rejects_candidate_worse_than_the_grader_baseline():
    decision = evaluate_gate(metrics(0.2530, 0.2700, 0.2510))

    assert not decision.promote
    assert "WORSE_THAN_BASELINE" in decision.reasons


def test_rejects_when_too_few_evaluation_rows():
    decision = evaluate_gate(metrics(0.2400, 0.2500, 0.2510, n=99))

    assert not decision.promote
    assert "TOO_FEW_EVAL_ROWS" in decision.reasons


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_rejects_non_finite_candidate_metrics(bad):
    decision = evaluate_gate(metrics(bad, 0.2500, 0.2510))

    assert not decision.promote
    assert "NON_FINITE" in decision.reasons


def test_first_model_needs_only_to_match_the_baseline():
    ok = evaluate_gate(metrics(0.2500, None, 0.2510))
    bad = evaluate_gate(metrics(0.2600, None, 0.2510))

    assert ok.promote
    assert not bad.promote and bad.reasons == ("WORSE_THAN_BASELINE",)


def test_every_failed_criterion_is_reported():
    decision = evaluate_gate(metrics(0.2600, 0.2500, 0.2510, n=10))

    assert set(decision.reasons) == {"TOO_FEW_EVAL_ROWS", "NO_IMPROVEMENT", "WORSE_THAN_BASELINE"}


def test_decision_carries_criteria_and_measurements_for_evidence():
    decision = evaluate_gate(metrics(0.2400, 0.2500, 0.2510))

    assert decision.criteria["min_improvement"] == 0.0005
    assert decision.measured["candidate_brier"] == 0.2400
    assert decision.as_dict()["promote"] is True


def test_custom_config_is_respected():
    lenient = GateConfig(min_improvement=0.0, max_baseline_excess=0.01)

    assert evaluate_gate(metrics(0.2600, 0.2650, 0.2510), lenient).promote
