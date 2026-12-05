"""The fixed candidate grid. Complexity ranks drive the one-standard-error tie-break."""
from __future__ import annotations

from functools import partial
from typing import Callable

from nvda.model.estimators import BaseRate, Boosted, Logistic, ShrunkLogistic

Factory = Callable[[], object]

LOGISTIC_C = (0.01, 0.1, 1.0)
SHRINK_LAMBDAS = (0.25, 0.5)


def candidates() -> dict[str, tuple[int, Factory]]:
    """name -> (complexity rank, zero-argument factory)."""
    grid: dict[str, tuple[int, Factory]] = {
        "base_rate_60": (0, partial(BaseRate, 60)),
        "base_rate_all": (0, partial(BaseRate, None)),
    }
    for c in LOGISTIC_C:
        for lam in SHRINK_LAMBDAS:
            grid[f"shrunk_c{c:g}_l{lam:g}"] = (1, partial(ShrunkLogistic, c, lam))
    for c in LOGISTIC_C:
        grid[f"logistic_c{c:g}"] = (2, partial(Logistic, c))
    grid["boosted"] = (3, Boosted)
    return grid
