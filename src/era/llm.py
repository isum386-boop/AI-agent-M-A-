"""One interface to every model, with caching, retries, full logging, and a budget.

Why each feature exists:
- Same prompts for every model, so the model is what varies. Settings a provider rejects
  (Claude refuses `temperature`) live per model in models.toml, not in the experiment code.
- Disk cache keyed on everything that affects the answer, plus sample_idx: reruns are free
  and reproducible, while setup B still gets distinct samples.
- JSONL log of every call: hosted models change, so the log is your record.
- Budget: no new call starts once the budget is spent. Calls already running finish, so
  the overshoot is at most one round.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CACHE_DIR, ModelSpec


class BudgetExceeded(RuntimeError):
    pass


KEY_FOR = {"openrouter": "OPENROUTER_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def key_problem(specs: list[ModelSpec], env_file: Path) -> str | None:
    """Why the API key won't work, in plain words and without ever showing it."""
    for spec in specs:
        name = KEY_FOR.get(spec.litellm_id.split("/")[0])
        if spec.is_fake or name is None:
            continue
        key = os.environ.get(name, "")
        if not key.strip():
            if env_file.exists():
                why = f"{env_file} has nothing after {name}=. Paste the key there and save the file."
            elif env_file.with_name(".env.txt").exists():
                why = f"The file is called .env.txt. Rename it to .env in {env_file.parent}."
            else:
                why = f"There is no .env file in {env_file.parent}. Copy .env.example to .env and add the key."
            return f"No API key found. {why}"
        if name == "OPENROUTER_API_KEY" and not key.startswith("sk-or-"):
            return (f"The {name} in {env_file} doesn't look right: OpenRouter keys start with sk-or-. "
                    "Check for quotation marks, missing characters or a different key.")
    return None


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
    finish_reason: str = ""
    host: str = ""  # which company's servers answered (OpenRouter only)


BUSY_WAITS = (15, 30, 60, 120)  # seconds


def patiently(call, waits=BUSY_WAITS, sleep=time.sleep):
    """Popular open models are often briefly 'rate-limited'. Waiting a minute or two usually
    fixes it, so do that instead of giving up on the task."""
    for wait in waits:
        try:
            return call()
        except Exception as e:
            if type(e).__name__ != "RateLimitError":
                raise
            print(f"  hosts are busy, trying again in {wait} seconds", flush=True)
            sleep(wait)
    return call()


class LLMClient:
    def __init__(self, models: dict[str, ModelSpec], budget_usd: float,
                 log_path: Path, cache_dir: Path = CACHE_DIR, fake_responder=None):
        self.models = models
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.log_path = log_path
        self.cache_dir = cache_dir
        self.fake_responder = fake_responder or _default_fake
        self._lock = threading.Lock()  # members of a round are asked in parallel
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def complete(self, model_key: str, messages: list[dict], *, sample_idx: int = 0) -> LLMResponse:
        spec = self.models[model_key]
        if not spec.is_fake and not spec.priced:
            raise ValueError(f"Set prices for '{model_key}' in models.toml so the budget guard works.")

        key = hashlib.sha256(json.dumps(
            [spec.litellm_id, messages, spec.params, spec.max_tokens, sample_idx], sort_keys=True
        ).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            resp = LLMResponse(**{**json.loads(cache_file.read_text()), "cached": True})
            self._log(resp, spec, messages, sample_idx)
            return resp

        with self._lock:
            if self.spent_usd >= self.budget_usd:
                raise BudgetExceeded(f"Spent ${self.spent_usd:.2f} of ${self.budget_usd:.2f}")
        t0, host = time.monotonic(), ""
        if spec.is_fake:
            text, tin, tout, finish = self.fake_responder(messages, sample_idx, spec.litellm_id), 0, 0, "stop"
        else:
            import litellm  # imported lazily so tests run without network
            litellm.suppress_debug_info = True  # its help text buries our own messages
            r = patiently(lambda: litellm.completion(
                model=spec.litellm_id, messages=messages, num_retries=2, timeout=600,
                max_tokens=spec.max_tokens, **spec.params))
            text = r.choices[0].message.content or ""
            finish = r.choices[0].finish_reason or ""
            tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens
            host = str(getattr(r, "provider", "") or "")
        cost = (tin * spec.input_per_mtok + tout * spec.output_per_mtok) / 1e6
        with self._lock:
            self.spent_usd += cost

        resp = LLMResponse(text, model_key, spec.litellm_id, tin, tout, cost,
                           time.monotonic() - t0, cached=False, finish_reason=finish, host=host)
        if text and finish != "length":  # a cut-off answer must not be replayed from cache
            # Write under a temporary name first: another thread asking the same thing must
            # never read a half-written answer.
            part = cache_file.with_name(f"{key}.{threading.get_ident()}.part")
            part.write_text(json.dumps(asdict(resp)))
            try:
                os.replace(part, cache_file)
            except PermissionError:  # Windows: someone is reading the same answer right now
                part.unlink(missing_ok=True)
        self._log(resp, spec, messages, sample_idx)
        return resp

    def _log(self, resp: LLMResponse, spec: ModelSpec, messages, sample_idx):
        line = json.dumps({"ts": time.time(), **asdict(resp), "params": spec.params,
                           "sample_idx": sample_idx, "messages": messages}) + "\n"
        with self._lock, self.log_path.open("a") as f:
            f.write(line)


def _default_fake(messages: list[dict], sample_idx: int, litellm_id: str = "fake") -> str:
    """Deterministic stand-in: a probability derived from the prompt hash."""
    seed = messages[-1]["content"] + str(sample_idx) + litellm_id
    h = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    p = 0.3 + (h % 400) / 1000  # 0.30 to 0.70
    return json.dumps({"probability_up": round(p, 3), "rationale": "fake model", "key_evidence": []})
