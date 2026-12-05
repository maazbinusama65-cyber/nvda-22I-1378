"""Serving-model provider: loads the registry's current model and guards it before every prediction.

Guards (DECISIONS D5): the model's `trained_through` must not exceed the event's `as_of`, and the
library versions recorded at save time must match the running ones (pickles are version-bound).
When a guard fails or the registry is empty, a fallback model is fitted on the visible bars only.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn

from nvda.data.snapshot import safe_canonical_sha256
from nvda.features import FEATURE_COLUMNS, make_dataset
from nvda.model.candidates import candidates
from nvda.model.persist import ModelIntegrityError, load_manifest, load_model, save_model, sha256_file
from nvda.model.registry import ModelRegistry, RegistryError

log = logging.getLogger(__name__)
SERVING_CANDIDATE = "shrunk_c0.01_l0.25"
MIN_FALLBACK_ROWS = 100


@dataclass(frozen=True)
class ServingModel:
    model: Any
    manifest: dict[str, Any]
    source: str  # "registry" | "fallback"

    @property
    def version(self) -> str:
        return self.manifest["model_version"]


def libraries_match(manifest: dict[str, Any]) -> bool:
    saved = manifest.get("libraries", {})
    return saved.get("scikit_learn") == sklearn.__version__ and saved.get("numpy") == np.__version__ \
        and saved.get("pandas") == pd.__version__


class ServingProvider:
    def __init__(self, registry: ModelRegistry, fallback_dir: str | Path) -> None:
        self.registry = registry
        self.fallback_dir = Path(fallback_dir)
        self._lock = threading.Lock()
        self._loaded: ServingModel | None = None

    # --------------------------------------------------------------- registry

    def reload(self) -> ServingModel | None:
        """(Re)load the registry's serving model atomically; keeps the previous one if loading fails."""
        try:
            model, manifest = self.registry.load_current()
        except (RegistryError, ModelIntegrityError, OSError, ValueError, KeyError) as exc:
            log.warning("serving model not loadable: %s", exc)
            return self._loaded
        loaded = ServingModel(model, manifest, "registry")
        with self._lock:
            self._loaded = loaded
        return loaded

    @property
    def loaded(self) -> ServingModel | None:
        with self._lock:
            return self._loaded

    @property
    def ready(self) -> bool:
        return self.loaded is not None

    # ------------------------------------------------------------------ guard

    def for_event(self, as_of: str, bars: Sequence[dict[str, Any]]) -> tuple[ServingModel | None, str | None]:
        """Model safe to use at `as_of`, plus a note describing why a fallback was needed (or None)."""
        current = self.loaded or self.reload()
        if current is not None:
            if current.manifest["trained_through"] > as_of:
                note = f"TRAINED_THROUGH_AFTER_AS_OF:{current.manifest['trained_through']}>{as_of}"
            elif not libraries_match(current.manifest):
                note = "LIBRARY_VERSION_MISMATCH"
            else:
                return current, None
        else:
            note = "NO_REGISTRY_MODEL"
        return self._fallback(as_of, bars), note

    def _fallback(self, as_of: str, bars: Sequence[dict[str, Any]]) -> ServingModel | None:
        usable = [b for b in bars if b["date"] <= as_of]
        dataset = make_dataset(usable)
        if len(dataset.X) < MIN_FALLBACK_ROWS or dataset.y.nunique() < 2:
            return None
        trained_through = str(dataset.label_dates.max())
        data_sha = safe_canonical_sha256(usable)
        version = f"nvda-fb-{trained_through}-{(data_sha or 'none')[:8]}"
        path = self.fallback_dir / version / "model.joblib"
        if path.is_file():
            try:
                return ServingModel(load_model(path), load_manifest(path), "fallback")
            except (ModelIntegrityError, OSError, ValueError):
                pass
        model = candidates()[SERVING_CANDIDATE][1]().fit(dataset.X, dataset.y)
        manifest = save_model(model, path, model_version=version, trained_through=trained_through, data_sha256=data_sha,
                              feature_columns=list(FEATURE_COLUMNS), extra={"fallback": True})
        assert manifest["model_sha256"] == sha256_file(path)
        return ServingModel(model, manifest, "fallback")
