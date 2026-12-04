"""One interface to every model, with caching, full logging, and a hard budget.

Why each feature exists:
- Same call shape for Claude / GPT / DeepSeek, so model is the ONLY thing that varies.
- Disk cache keyed on (model, messages, temperature, sample_idx): reruns are free and
  reproducible, while setup B still gets distinct samples via sample_idx.
- JSONL log of every call: providers silently update models, so the log is your record.
- Budget guard: raises before you overspend.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CACHE_DIR, ModelSpec


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model_key: str
    litellm_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool


class LLMClient:
    def __init__(self, models: dict[str, ModelSpec], budget_usd: float,
                 log_path: Path, cache_dir: Path = CACHE_DIR, fake_responder=None):
        self.models = models
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.log_path = log_path
        self.cache_dir = cache_dir
        self.fake_responder = fake_responder or _default_fake
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, model_key: str, messages: list[dict], *,
                 temperature: float = 0.7, max_tokens: int = 1500,
                 sample_idx: int = 0) -> LLMResponse:
        spec = self.models[model_key]
        if not spec.is_fake and not spec.priced:
            raise ValueError(f"Set prices for '{model_key}' in models.toml so the budget guard works.")
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(f"Spent ${self.spent_usd:.2f} of ${self.budget_usd:.2f}")

        key = hashlib.sha256(json.dumps(
            [spec.litellm_id, messages, temperature, max_tokens, sample_idx], sort_keys=True
        ).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            resp = LLMResponse(**{**json.loads(cache_file.read_text()), "cached": True})
            self._log(resp, messages, temperature, sample_idx)
            return resp

        t0 = time.monotonic()
        if spec.is_fake:
            text, tin, tout = self.fake_responder(messages, sample_idx, spec.litellm_id), 0, 0
        else:
            import litellm  # imported lazily so tests run without network
            r = litellm.completion(model=spec.litellm_id, messages=messages,
                                   temperature=temperature, max_tokens=max_tokens)
            text = r.choices[0].message.content or ""
            tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens
        cost = (tin * spec.input_per_mtok + tout * spec.output_per_mtok) / 1e6
        self.spent_usd += cost

        resp = LLMResponse(text, model_key, spec.litellm_id, tin, tout, cost,
                           time.monotonic() - t0, cached=False)
        cache_file.write_text(json.dumps(asdict(resp)))
        self._log(resp, messages, temperature, sample_idx)
        return resp

    def _log(self, resp: LLMResponse, messages, temperature, sample_idx):
        with self.log_path.open("a") as f:
            f.write(json.dumps({"ts": time.time(), **asdict(resp), "temperature": temperature,
                                "sample_idx": sample_idx, "messages": messages}) + "\n")


def _default_fake(messages: list[dict], sample_idx: int, litellm_id: str = "fake") -> str:
    """Deterministic stand-in: a probability derived from the prompt hash."""
    seed = messages[-1]["content"] + str(sample_idx) + litellm_id
    h = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    p = 0.3 + (h % 400) / 1000  # 0.30 to 0.70
    return json.dumps({"probability_up": round(p, 3), "rationale": "fake model", "key_evidence": []})
