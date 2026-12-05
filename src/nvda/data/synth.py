"""Deterministic, clearly synthetic NVDA-shaped bars for tests and demos. NOT market data."""
from __future__ import annotations

import math
import random
from datetime import date, timedelta

from nvda.data.validate import Bar


def business_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def generate_bars(rows: int, start: date = date(2019, 1, 2), seed: int = 1378) -> list[Bar]:
    rng = random.Random(seed)
    price = 100.0
    bars: list[Bar] = []
    for day in business_days(start, rows):
        close = price * math.exp(rng.gauss(0.0005, 0.02))
        open_ = price * (1 + rng.gauss(0, 0.004))
        high = max(open_, close) * (1 + abs(rng.gauss(0, 0.006)))
        low = min(open_, close) * (1 - abs(rng.gauss(0, 0.006)))
        bars.append(
            {
                "date": day.isoformat(),
                "open": round(open_, 4),
                "high": round(high, 4),
                "low": round(low, 4),
                "close": round(close, 4),
                "volume": int(rng.lognormvariate(math.log(2e8), 0.25)),
            }
        )
        price = close
    return bars


def shifted_continuation(
    last_bar: Bar, rows: int, *, vol_multiplier: float = 2.0, drift: float = -0.002, seed: int = 2024
) -> list[Bar]:
    """SIMULATED sessions that follow `last_bar` with changed volatility and drift (a regime shift).

    Used only to build the second ("changed") data snapshot and drift tests. NOT market data.
    """
    rng = random.Random(seed)
    price = float(last_bar["close"])
    start = date.fromisoformat(last_bar["date"]) + timedelta(days=1)
    bars: list[Bar] = []
    for day in business_days(start, rows):
        close = price * math.exp(rng.gauss(drift, 0.022 * vol_multiplier))
        open_ = price * (1 + rng.gauss(0, 0.004 * vol_multiplier))
        high = max(open_, close) * (1 + abs(rng.gauss(0, 0.006 * vol_multiplier)))
        low = min(open_, close) * (1 - abs(rng.gauss(0, 0.006 * vol_multiplier)))
        bars.append(
            {
                "date": day.isoformat(),
                "open": round(open_, 4),
                "high": round(high, 4),
                "low": round(low, 4),
                "close": round(close, 4),
                "volume": int(rng.lognormvariate(math.log(4e7), 0.35)),
            }
        )
        price = close
    return bars
