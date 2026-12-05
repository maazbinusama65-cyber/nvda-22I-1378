"""One full training cycle: evaluate on a later holdout, gate, register, promote, log to MLflow."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import mlflow

from nvda.data.snapshot import canonical_sha256
from nvda.features import FEATURE_COLUMNS, Dataset, make_dataset
from nvda.model.candidates import candidates
from nvda.model.evaluate import BASELINE_WINDOW, brier, grader_baseline_probability
from nvda.model.gate import FROZEN_GATE, GateConfig, evaluate_gate
from nvda.model.registry import ModelRegistry

# MLflow 3 treats the file store as maintenance-mode and refuses it unless opted in. It is only the
# local/offline tracking store here; the Compose MLflow server (Phase 6) uses a database backend.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


@dataclass(frozen=True)
class CycleResult:
    decision: str  # promoted | rejected | blocked
    version: str | None
    reasons: tuple[str, ...]
    mlflow_run_id: str
    measured: dict[str, Any]


def compare_on_holdout(dataset: Dataset, factory: Any, incumbent: Any | None, holdout_rows: int) -> dict[str, Any]:
    """Score candidate, incumbent and grader baseline on the same most-recent rows.

    The candidate is fitted only on rows before the holdout. The incumbent is scored as it is; if it
    already saw some holdout rows its score is flattered, which makes promotion harder, not easier.
    """
    n = len(dataset.X)
    split = n - holdout_rows
    train_cutoff = str(dataset.label_dates.iloc[:split].max())
    if train_cutoff > dataset.X.index[split]:
        raise RuntimeError("holdout split would leak future labels into the candidate")

    X_test, y_test = dataset.X.iloc[split:], dataset.y.iloc[split:]
    candidate_p = factory().fit(dataset.X.iloc[:split], dataset.y.iloc[:split]).predict_up(X_test)
    baseline_p = [
        grader_baseline_probability(dataset.y.iloc[max(0, t - BASELINE_WINDOW) : t].tolist()) for t in range(split, n)
    ]
    return {
        "candidate_brier": brier(y_test, candidate_p),
        "incumbent_brier": brier(y_test, incumbent.predict_up(X_test)) if incumbent is not None else None,
        "baseline_brier": brier(y_test, baseline_p),
        "n_eval": int(len(y_test)),
        "train_cutoff": train_cutoff,
    }


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_training_cycle(
    bars: Sequence[Mapping[str, Any]],
    *,
    registry: ModelRegistry,
    factory_name: str,
    tracking_uri: str,
    experiment: str,
    gate: GateConfig = FROZEN_GATE,
    dvc_md5: str | None = None,
    trigger: str = "manual",
) -> CycleResult:
    dataset = make_dataset(bars)
    data_sha = canonical_sha256(list(bars))
    factory = candidates()[factory_name][1]
    incumbent_version = (registry.current() or {}).get("version")
    proposed = registry.next_version()

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "candidate": factory_name,
                "trigger": trigger,
                "data_sha256": data_sha,
                "dvc_md5": dvc_md5 or "none",
                "git_sha": _git_sha(),
                "n_rows": len(dataset.X),
                "last_bar": bars[-1]["date"],
                "incumbent_version": incumbent_version or "none",
                **{f"gate_{k}": v for k, v in gate.__dict__.items()},
            }
        )
        base_record = {"mlflow_run_id": run.info.run_id, "data_sha256": data_sha, "dvc_md5": dvc_md5, "trigger": trigger}

        if len(dataset.X) - gate.holdout_rows < gate.min_train_rows:
            reasons = ("INSUFFICIENT_TRAIN_ROWS",)
            measured: dict[str, Any] = {"n_rows": len(dataset.X)}
            registry.block({"reasons": list(reasons), "measured": measured, **base_record})
            mlflow.set_tags({"decision": "blocked"})
            mlflow.log_dict({"promote": False, "reasons": list(reasons), "measured": measured}, "gate_decision.json")
            return CycleResult("blocked", None, reasons, run.info.run_id, measured)

        incumbent = registry.load_current()[0] if incumbent_version else None
        measured = compare_on_holdout(dataset, factory, incumbent, gate.holdout_rows)
        decision = evaluate_gate(measured, gate)
        mlflow.log_metrics({k: v for k, v in measured.items() if isinstance(v, (int, float)) and v is not None})
        mlflow.log_dict(decision.as_dict(), "gate_decision.json")

        if not decision.promote:
            registry.reject(
                None,
                {"proposed_version": proposed, "registered": False, "decision": decision.as_dict(), **base_record},
            )
            mlflow.set_tags({"decision": "rejected", "candidate_version": proposed})
            return CycleResult("rejected", None, decision.reasons, run.info.run_id, measured)

        final = factory().fit(dataset.X, dataset.y)  # serving model uses every labelled row
        manifest = registry.add_version(
            proposed,
            final,
            trained_through=str(dataset.label_dates.max()),
            data_sha256=data_sha,
            feature_columns=list(FEATURE_COLUMNS),
            extra={"candidate": factory_name, "mlflow_run_id": run.info.run_id, "dvc_md5": dvc_md5, "gate": decision.as_dict()},
        )
        mlflow.log_artifact(str(registry.model_path(proposed)))
        mlflow.log_artifact(str(registry.model_path(proposed).with_suffix(".json")))
        registry.promote(proposed, {"decision": decision.as_dict(), "model_sha256": manifest["model_sha256"], **base_record})
        mlflow.set_tags({"decision": "promoted", "model_version": proposed, "candidate_version": proposed})
        return CycleResult("promoted", proposed, decision.reasons, run.info.run_id, measured)
