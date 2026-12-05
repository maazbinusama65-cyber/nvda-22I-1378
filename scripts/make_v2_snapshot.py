"""Build data/sim/nvda_v2.csv: the real v1 rows plus SIMULATED shifted sessions (the 'changed' snapshot)."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nvda.data.loader import load_clean_csv  # noqa: E402
from nvda.data.synth import shifted_continuation  # noqa: E402

FIELDS = ("date", "open", "high", "low", "close", "volume")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "data/raw/nvda.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/sim/nvda_v2.csv")
    parser.add_argument("--rows", type=int, default=150)
    args = parser.parse_args()

    base = load_clean_csv(args.base)
    if not base.ok:
        raise SystemExit("base dataset has validation errors")
    rows = [*base.clean, *shifted_continuation(base.clean[-1], args.rows)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows ({args.rows} simulated) to {args.output}")


if __name__ == "__main__":
    main()
