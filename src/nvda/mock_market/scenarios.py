"""Builders for mock-market data: normal sessions followed by an optional regime shift."""
from __future__ import annotations

from typing import Any, Sequence

from nvda.data.synth import generate_bars, shifted_continuation


def build_bars(
    *, warmup_rows: int = 200, n_events: int = 8, shift_after: int | None = None, seed: int = 7
) -> list[dict[str, Any]]:
    """`warmup_rows` history bars, then `n_events + 1` future bars (the last is the final target day).

    From event index `shift_after` on, volatility doubles and drift turns negative (SIMULATED drift).
    """
    history = generate_bars(warmup_rows, seed=seed)
    future_rows = n_events + 1
    calm = future_rows if shift_after is None else shift_after
    bars = list(history)
    if calm > 0:
        bars += shifted_continuation(bars[-1], calm, vol_multiplier=1.0, drift=0.0005, seed=seed + 1)
    if shift_after is not None and future_rows - calm > 0:
        bars += shifted_continuation(bars[-1], future_rows - calm, vol_multiplier=2.5, drift=-0.004, seed=seed + 2)
    return bars


def history_of(bars: Sequence[dict[str, Any]], warmup_rows: int) -> list[dict[str, Any]]:
    return [dict(b) for b in bars[:warmup_rows]]
