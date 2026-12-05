"""Run one training cycle (gate + registry + MLflow) on a CSV. Used by `make train` and, later, the agent."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nvda.data.loader import load_clean_csv  # noqa: E402
from nvda.model.lifecycle import run_training_cycle  # noqa: E402
from nvda.model.registry import ModelRegistry  # noqa: E402

SERVING_CANDIDATE = "shrunk_c0.01_l0.25"


def dvc_md5(csv_path: Path) -> str | None:
    pointer = csv_path.with_name(csv_path.name + ".dvc")
    if not pointer.is_file():
        return None
    match = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text(encoding="utf-8"))
    return match.group(1) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/raw/nvda.csv")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "state")
    parser.add_argument("--candidate", default=SERVING_CANDIDATE)
    parser.add_argument("--trigger", default="manual")
    parser.add_argument("--export-evidence", type=Path, help="copy manifest + promotion log here")
    args = parser.parse_args()

    validation = load_clean_csv(args.csv)
    if not validation.ok:
        raise SystemExit(f"dataset has validation errors: {validation.errors[:3]}")

    registry = ModelRegistry(args.state_dir / "registry")
    result = run_training_cycle(
        validation.clean,
        registry=registry,
        factory_name=args.candidate,
        tracking_uri=(args.state_dir / "mlruns").resolve().as_uri(),
        experiment="nvda-direction",
        dvc_md5=dvc_md5(args.csv),
        trigger=args.trigger,
    )
    print(json.dumps({"decision": result.decision, "version": result.version, "reasons": result.reasons,
                      "mlflow_run_id": result.mlflow_run_id, "measured": result.measured}, indent=2))

    if args.export_evidence:
        args.export_evidence.mkdir(parents=True, exist_ok=True)
        if registry.current():
            shutil.copy(registry.model_path(registry.current()["version"]).with_suffix(".json"),
                        args.export_evidence / "model_manifest.json")
        if registry.log_path.is_file():
            shutil.copy(registry.log_path, args.export_evidence / "promotions.jsonl")


if __name__ == "__main__":
    main()
