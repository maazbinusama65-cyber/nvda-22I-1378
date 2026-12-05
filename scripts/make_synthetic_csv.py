"""Generate a deterministic, clearly synthetic NVDA-shaped CSV.

This is a stand-in until the instructor's real development CSV is available. It exists so the
pipeline, DVC and tests can be exercised end to end. It is NOT market data.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

FIELDS = ("date", "open", "high", "low", "close", "volume")


def business_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def generate(rows: int, start: date, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    price = 100.0
    out: list[dict[str, object]] = []
    for day in business_days(start, rows):
        daily = rng.gauss(0.0005, 0.02)
        open_ = price * (1 + rng.gauss(0, 0.004))
        close = price * math.exp(daily)
        high = max(open_, close) * (1 + abs(rng.gauss(0, 0.006)))
        low = min(open_, close) * (1 - abs(rng.gauss(0, 0.006)))
        volume = int(rng.lognormvariate(math.log(2e8), 0.25))
        out.append(
            {
                "date": day.isoformat(),
                "open": round(open_, 4),
                "high": round(high, 4),
                "low": round(low, 4),
                "close": round(close, 4),
                "volume": volume,
            }
        )
        price = close
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2019, 1, 2))
    parser.add_argument("--seed", type=int, default=1378)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(generate(args.rows, args.start, args.seed))


if __name__ == "__main__":
    main()
