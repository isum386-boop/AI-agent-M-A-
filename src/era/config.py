"""Paths and the model registry (models.toml)."""
from __future__ import annotations

import os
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
    origin: str = ""    # where the lab is based, e.g. "US", "CN"
    weights: str = ""   # "open" or "closed"
    lab: str = ""       # who trained it, e.g. "Anthropic"

    @property
    def is_fake(self) -> bool:
        return self.litellm_id.startswith("fake")

    @property
    def priced(self) -> bool:
        return self.input_per_mtok > 0 or self.output_per_mtok > 0


def load_models(path: Path | None = None) -> dict[str, ModelSpec]:
    path = path or Path(os.environ.get("ERA_MODELS", ROOT / "models.toml"))
    raw = tomllib.loads(path.read_text())["models"]
    out = {}
    for key, m in raw.items():
        cutoff = m.get("training_cutoff") or ""
        out[key] = ModelSpec(
            key=key,
            litellm_id=m["litellm_id"],
            training_cutoff=date.fromisoformat(cutoff) if cutoff else None,
            input_per_mtok=float(m.get("input_per_mtok", 0)),
            output_per_mtok=float(m.get("output_per_mtok", 0)),
            origin=m.get("origin", ""),
            weights=m.get("weights", ""),
            lab=m.get("lab", ""),
        )
    return out
