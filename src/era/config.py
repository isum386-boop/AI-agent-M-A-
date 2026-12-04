"""Paths and the model registry (models.toml)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / ".llm_cache"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    litellm_id: str
    training_cutoff: date | None
    input_per_mtok: float
    output_per_mtok: float

    @property
    def is_fake(self) -> bool:
        return self.litellm_id == "fake"

    @property
    def priced(self) -> bool:
        return self.input_per_mtok > 0 or self.output_per_mtok > 0


def load_models(path: Path | None = None) -> dict[str, ModelSpec]:
    raw = tomllib.loads((path or ROOT / "models.toml").read_text())["models"]
    out = {}
    for key, m in raw.items():
        cutoff = m.get("training_cutoff") or ""
        out[key] = ModelSpec(
            key=key,
            litellm_id=m["litellm_id"],
            training_cutoff=date.fromisoformat(cutoff) if cutoff else None,
            input_per_mtok=float(m.get("input_per_mtok", 0)),
            output_per_mtok=float(m.get("output_per_mtok", 0)),
        )
    return out
