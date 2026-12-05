import pytest
from pathlib import Path

from nvda.agent.serving import SERVING_CANDIDATE
from nvda.features import FEATURE_COLUMNS, make_dataset
from nvda.mock_market.scenarios import build_bars
from nvda.model.candidates import candidates
from nvda.model.registry import ModelRegistry


@pytest.fixture(scope="session")
def trained_registry(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("trained") / "registry"
    bars = build_bars(warmup_rows=200, n_events=8)[:200]
    ds = make_dataset(bars)
    registry = ModelRegistry(root)
    model = candidates()[SERVING_CANDIDATE][1]().fit(ds.X, ds.y)
    registry.add_version("nvda-v1", model, trained_through=str(ds.label_dates.max()), data_sha256="0" * 64,
                         feature_columns=list(FEATURE_COLUMNS))
    registry.promote("nvda-v1", {"decision": {}})
    return root
