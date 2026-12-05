"""Phase 2: walk-forward model selection, one-shot holdout, final fit and persistence.

Selection uses rows before the holdout only. The holdout is evaluated once, for the chosen model
(other candidates are reported for reference and play no part in the choice).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nvda.data.loader import load_clean_csv  # noqa: E402
from nvda.data.snapshot import canonical_sha256  # noqa: E402
from nvda.features import FEATURE_COLUMNS, make_dataset  # noqa: E402
from nvda.model.candidates import candidates  # noqa: E402
from nvda.model.evaluate import (  # noqa: E402
    block_bootstrap_skill,
    block_loss_se,
    metrics_summary,
    select_model,
    walk_forward,
)
from nvda.model.persist import save_model  # noqa: E402

HOLDOUT = 250
INITIAL_TRAIN = 450
BLOCK = 21
MODEL_VERSION = "nvda-v1"
# Post-hoc requirement (see DECISIONS.md D6): serve a feature-based model so retraining is meaningful.
# It was statistically tied with the rule's pick (within one SE), so this costs no measurable accuracy.
SERVING = "shrunk_c0.01_l0.25"


def dvc_md5(dvc_file: Path) -> str | None:
    match = re.search(r"md5:\s*([0-9a-f]{32})", dvc_file.read_text(encoding="utf-8")) if dvc_file.is_file() else None
    return match.group(1) if match else None


def evaluate(frame: pd.DataFrame, seed: int) -> dict:
    """Metrics for a walk-forward frame, including the grader baseline and bootstrap skill."""
    model = metrics_summary(frame["y"], frame["p"])
    baseline = metrics_summary(frame["y"], frame["baseline_p"])
    half = metrics_summary(frame["y"], np.full(len(frame), 0.5))
    skill, lo, hi = block_bootstrap_skill(frame["y"], frame["p"], frame["baseline_p"], BLOCK, seed=seed)
    loss = (frame["p"] - frame["y"]) ** 2
    return {
        "model": model,
        "grader_baseline": baseline,
        "constant_half": half,
        "skill_vs_baseline": skill,
        "skill_ci95": [lo, hi],
        "mean_brier": model["brier"],
        "se": block_loss_se(loss, BLOCK),
    }


def json_safe(value):
    """Replace NaN/inf with None so the output is standard JSON."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def table(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/raw/nvda.csv")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()

    validation = load_clean_csv(args.csv)
    if not validation.ok:
        raise SystemExit(f"dataset has validation errors: {validation.errors[:3]}")
    bars = validation.clean
    dataset = make_dataset(bars)
    n = len(dataset.X)
    hold_start = n - HOLDOUT
    # The label of row hold_start-1 is the close of the first holdout session, so selection stops
    # one row earlier and never touches holdout information.
    sel_end = hold_start - 1
    registry = candidates()

    print(f"rows={len(bars)} labelled_complete={n} selection=[{INITIAL_TRAIN},{sel_end}) holdout=[{hold_start},{n})")

    selection = {name: evaluate(walk_forward(dataset, factory, start=INITIAL_TRAIN, end=sel_end, block=BLOCK), 1)
                 for name, (_, factory) in registry.items()}
    summaries = {name: {"mean_brier": r["mean_brier"], "se": r["se"], "complexity": registry[name][0]}
                 for name, r in selection.items()}
    chosen = select_model(summaries)

    # The holdout is scored exactly once, for the chosen model only.
    holdout = {
        name: evaluate(walk_forward(dataset, registry[name][1], start=hold_start, end=n, block=BLOCK), 2)
        for name in dict.fromkeys([chosen, SERVING])
    }

    # Final serving model: fit on every labelled row; its training cutoff is the last known bar date.
    final = registry[SERVING][1]().fit(dataset.X, dataset.y)
    trained_through = str(dataset.label_dates.max())
    manifest = save_model(
        final,
        args.artifacts / "model.joblib",
        model_version=MODEL_VERSION,
        trained_through=trained_through,
        data_sha256=canonical_sha256(bars),
        feature_columns=list(FEATURE_COLUMNS),
        extra={
            "candidate": SERVING,
            "rule_choice": chosen,
            "dvc_md5": dvc_md5(ROOT / "data/raw/nvda.csv.dvc"),
            "train_rows": n,
            "selection_metrics": selection[SERVING],
            "holdout_metrics": holdout[SERVING],
        },
    )

    args.evidence.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {"holdout": HOLDOUT, "initial_train": INITIAL_TRAIN, "block": BLOCK},
        "chosen": chosen,
        "serving": SERVING,
        "selection": selection,
        "holdout": holdout,
        "manifest": manifest,
    }
    (args.evidence / "phase2_results.json").write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )

    def row(name: str, result: dict) -> list[str]:
        m = result["model"]
        return [
            f"{name}{' **(chosen)**' if name == chosen else ''}",
            f"{m['brier']:.4f}",
            f"{result['se']:.4f}",
            f"{result['skill_vs_baseline'] * 100:+.2f}%",
            f"[{result['skill_ci95'][0] * 100:+.2f}%, {result['skill_ci95'][1] * 100:+.2f}%]",
            f"{m['log_loss']:.4f}",
            f"{m['accuracy']:.3f}",
            f"{m['balanced_accuracy']:.3f}",
        ]

    header = ["candidate", "Brier", "SE", "skill vs grader baseline", "95% block-bootstrap CI", "log loss", "acc", "bal acc"]
    ref = holdout[chosen]
    report = f"""# Phase 2 results (generated by `scripts/run_phase2.py`)

Data: `data/raw/nvda.csv` (DVC md5 `{manifest['extra']['dvc_md5']}`), {len(bars)} bars, {n} labelled complete rows.
Walk-forward, expanding window, {BLOCK}-row blocks, refit every block. Initial train {INITIAL_TRAIN} rows.
Selection region: rows [{INITIAL_TRAIN}, {sel_end}). Holdout: last {HOLDOUT} rows, scored once, for the chosen model only.
Skill = 1 - Brier(model) / Brier(grader baseline); positive means better than the 60-label baseline.

## Selection (holdout untouched)

{table([row(k, v) for k, v in sorted(selection.items(), key=lambda kv: kv[1]['mean_brier'])], header)}

Chosen by the one-standard-error rule (simplest model within one SE of the best mean Brier): **{chosen}**.

## Holdout (rule's pick and the serving model, scored once each)

{table([row(k, v) for k, v in sorted(holdout.items(), key=lambda kv: kv[1]['mean_brier'])], header)}

Serving model on holdout: Brier {holdout[SERVING]['model']['brier']:.4f} vs grader baseline {ref['grader_baseline']['brier']:.4f}
vs constant 0.5 {ref['constant_half']['brier']:.4f}.

## Serving model

`{MODEL_VERSION}`: {SERVING} (rule picked {chosen}), fitted on all {n} labelled rows, trained_through `{trained_through}`,
model_sha256 `{manifest['model_sha256']}`.
"""
    (args.evidence / "phase2_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
