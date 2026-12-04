"""Week 3: a single analyst agent (setup A's building block).

Week 4 extension point: add specialist agents (filings, news, valuation tool, critic) that
each return a Prediction, then combine them. Keep the Prediction shape so scoring still works.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .llm import LLMClient
from .store import PointInTimeStore
from .tasks import EpsObs, Task, eps_known_as_of

SYSTEM = """You are a sell-side equity analyst. Today's date is {as_of}.
You may use ONLY the documents and data provided below, all of which were public before today.
Do not use any knowledge of events, results, or prices after {as_of}, even if you think you know them.

Task: estimate the probability that {ticker}'s diluted EPS for the quarter ending {period_end}
will be HIGHER than the same quarter one year earlier ({prior_eps:.2f}).

Reply with JSON only:
{{"probability_up": <number between 0 and 1>, "rationale": "<3-5 sentences>", "key_evidence": ["<short quotes or facts>"]}}"""


@dataclass
class Prediction:
    model_key: str
    sample_idx: int
    probability: float | None
    rationale: str
    parse_ok: bool
    cost_usd: float


def parse_probability(text: str) -> tuple[float | None, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return _clip(float(d["probability_up"])), str(d.get("rationale", ""))
        except (ValueError, KeyError, TypeError):
            pass
    m = re.search(r'probability_up"?\s*[:=]\s*([0-9]*\.?[0-9]+)', text)
    return (_clip(float(m.group(1))), "") if m else (None, "")


def _clip(p: float) -> float:
    return min(max(p, 0.01), 0.99)  # avoid infinite log loss


def build_context(store: PointInTimeStore, task: Task, history: list[EpsObs],
                  n_docs: int = 3, chars_per_doc: int = 12_000) -> str:
    known = eps_known_as_of(history, task.as_of)[-12:]
    lines = ["## Quarterly diluted EPS history (as first reported)"]
    lines += [f"- quarter ending {o.period_end}: {o.eps:.2f}" for o in known]
    for d in store.documents(task.ticker, task.as_of, limit=n_docs):
        lines.append(f"\n## {d.kind} filed {d.available_at:%Y-%m-%d} (period {d.period})")
        lines.append(d.text()[:chars_per_doc])
    return "\n".join(lines)


class AnalystAgent:
    def __init__(self, model_key: str, temperature: float = 0.7):
        self.model_key = model_key
        self.temperature = temperature

    def predict(self, llm: LLMClient, context: str, task: Task, sample_idx: int = 0) -> Prediction:
        messages = [
            {"role": "system", "content": SYSTEM.format(
                as_of=task.as_of, ticker=task.ticker, period_end=task.period_end,
                prior_eps=task.prior_year_eps)},
            {"role": "user", "content": context},
        ]
        r = llm.complete(self.model_key, messages, temperature=self.temperature,
                         sample_idx=sample_idx)
        p, why = parse_probability(r.text)
        return Prediction(self.model_key, sample_idx, p, why, p is not None, r.cost_usd)
