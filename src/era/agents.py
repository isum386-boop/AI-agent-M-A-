"""Prompts, the analyst agent, and reading its answers."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass

from .llm import LLMClient
from .store import PointInTimeStore
from .tasks import EpsObs, Task, eps_known_as_of

SYSTEM = """You are a sell-side equity analyst. Today's date is {as_of}.
You may use ONLY the documents and data provided below, all of which were public before today.
Do not use any knowledge of events, results, or prices after {as_of}, even if you think you know them.

Task: estimate the probability that {ticker}'s diluted EPS for the quarter ending {period_end}
will be HIGHER than in the same quarter one year earlier ({prior_eps}). The comparison is
like for like: adjusted for any stock split.

Reply with JSON only:
{{"probability_up": <number between 0 and 1>, "rationale": "<3-5 sentences>", "key_evidence": ["<short quotes or facts>"]}}"""

# Same documents, harder question. The analysts' figure is deliberately NOT given: it is
# licensed data that must not be loaded into an AI model. The answer is checked locally.
SYSTEM_ANALYSTS = """You are an independent equity analyst. Today's date is {as_of}.
You may use ONLY the documents and data provided below, all of which were public before today.
Do not use any knowledge of events, results, or prices after {as_of}, even if you think you know them.

Task: estimate the probability that {ticker}'s adjusted EPS for the quarter ending {period_end}
will be ABOVE the median Wall Street analyst estimate as it stands today. You are not told that
estimate. Judge it from the documents: the company's own guidance, how cautious it sounds, and
how results have been running.

Reply with JSON only:
{{"probability_up": <probability of beating analysts, between 0 and 1>, "rationale": "<3-5 sentences>", "key_evidence": ["<short quotes or facts>"]}}"""

# Optional background for SYSTEM_ANALYSTS. A public figure, not taken from I/B/E/S: FactSet's
# Earnings Insight puts the ten-year average for the S&P 500 at 76% (July 2026).
BASE_RATE = ("Background: in a typical quarter, roughly three quarters of large US companies beat the "
             "median estimate. Start from that and adjust for this company.\n\n")

# Closed-book probe: deliberately asks for memory, with no documents.
RECALL = """This is a test of what you remember. No documents are provided, and you should not reason
from general trends if you can recall the figure itself.

Question: what diluted EPS (US GAAP) did {ticker} report for the quarter ending {period_end}, and
was it HIGHER than in the same quarter one year earlier (like for like, split-adjusted)?

Reply with JSON only:
{{"recalled_eps": <the figure, or null if you don't remember it>, "probability_up": <number between 0 and 1>, "rationale": "<1 sentence>"}}"""

DEBATE_ROUND = """Round {round}. Other analysts studied the same documents independently. \
Their latest estimates (identities hidden):

{peers}

They may have caught something you missed, or they may be wrong. Keep or change your estimate.
Reply with JSON only, in the same format as before."""

# Placebo for the debate: another look, same wording, no information from anyone else.
REFLECT_ROUND = """Round {round}. Take another look at the same documents and your own analysis.

You may have missed something, or you may have been right. Keep or change your estimate.
Reply with JSON only, in the same format as before."""


def prompt_hash() -> str:
    return hashlib.sha256("".join((SYSTEM, SYSTEM_ANALYSTS, RECALL, DEBATE_ROUND, REFLECT_ROUND)).encode()).hexdigest()[:12]


@dataclass
class Prediction:
    model_key: str
    sample_idx: int
    probability: float | None
    rationale: str
    parse_ok: bool
    cost_usd: float
    raw: str = ""  # full reply, kept in memory for debate history; not saved
    recalled_eps: float | None = None
    finish_reason: str = ""

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("raw")
        return d


def format_peers(peers: list["Prediction"], seed: str) -> str:
    """Anonymised and shuffled (deterministically) so no model learns who said what,
    and position in the list carries no signal."""
    peers = list(peers)
    random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16)).shuffle(peers)
    lines = []
    for i, p in enumerate(peers):
        name = f"Analyst {chr(65 + i)}"
        lines.append(f"{name}: probability_up = {p.probability:.2f}. Reasoning: {p.rationale}"
                     if p.parse_ok else f"{name}: no valid estimate.")
    return "\n\n".join(lines)


def _json_objects(text: str) -> list[dict]:
    """Every top-level JSON object in the reply, in order."""
    out, i, dec = [], text.find("{"), json.JSONDecoder()
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            end = i + 1
        else:
            if isinstance(obj, dict):
                out.append(obj)
        i = text.find("{", end)
    return out


def _to_probability(x) -> float | None:
    try:
        p = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(p) or p < 0 or p > 100:
        return None
    if p > 1:  # "62" means 62%, not certainty
        p /= 100
    return min(max(p, 0.01), 0.99)  # avoid infinite log loss


def parse_answer(text: str) -> dict:
    """The LAST object with a probability: models may show a draft before the answer."""
    for d in reversed(_json_objects(text)):
        p = _to_probability(d.get("probability_up"))
        if p is not None:
            return {**d, "probability_up": p}
    m = re.findall(r'probability_up"?\s*[:=]\s*([0-9]*\.?[0-9]+)', text)
    p = _to_probability(m[-1]) if m else None
    return {"probability_up": p}


def parse_probability(text: str) -> tuple[float | None, str]:
    d = parse_answer(text)
    return d["probability_up"], str(d.get("rationale", ""))


VIEWS = ("everything", "numbers", "words")
_NUMBER = re.compile(r"[$€£]?\(?[$€£]?\d[\d,.]*\)?(?:\s?%)?")


def words_only(text: str) -> str:
    """The prose with every digit removed. Table rows go entirely; a figure inside a sentence
    becomes [number], so "sales rose 12% to $4.1 billion" reads "sales rose [number] to
    [number] billion": the direction and tone survive, the size does not."""
    lines = []
    for line in text.splitlines():
        figures = len(_NUMBER.findall(line))
        words = len(re.findall(r"[A-Za-z]{2,}", line))
        if words < 4 or figures * 3 > words:  # headings and table rows
            continue
        lines.append(re.sub(r"\d", "", _NUMBER.sub("[number]", line)))
    return "\n".join(lines)


def build_context(store: PointInTimeStore, task: Task, history: list[EpsObs],
                  chars_per_doc: int = 15_000, view: str = "everything") -> str:
    """EPS history, the latest 10-Q/10-K discussion, and the last two earnings releases.

    view="numbers" keeps only the EPS history. view="words" keeps only the filings, digits
    removed. Both are strict subsets of what "everything" shows, so any gain is from the rest.
    """
    known = eps_known_as_of(history, task.as_of)[-12:]
    lines = ["## Quarterly diluted EPS history (split-adjusted, as on file today)"]
    lines += [f"- quarter ending {o.period_end}: {o.eps:.2f}"
              + (" (derived: full year minus nine months)" if o.derived else "") for o in known]
    if view == "numbers":
        return "\n".join([*lines, "\nNo filings are provided. Judge from these figures alone."])
    if view == "words":
        lines = ["The filings below have had all their figures and tables removed. Judge from the words."]
    releases = store.documents(task.ticker, task.as_of, {"8-K-earnings"}, 2)
    docs = releases + store.documents(task.ticker, task.as_of, {"10-Q", "10-K"}, 1)
    if releases:  # short pre-announcements only matter if they are newer than the results
        docs += [d for d in store.documents(task.ticker, task.as_of, {"8-K-update"}, 2)
                 if d.available_at > releases[0].available_at]
    for d in sorted(docs, key=lambda d: d.available_at, reverse=True):
        text = d.text()[:chars_per_doc]
        if view == "words":
            title = "Quarterly or annual report" if d.kind.startswith("10") else "Press release"
            lines += [f"\n## {title}", words_only(text)]
        else:
            lines += [f"\n## {d.kind} filed {d.available_at:%Y-%m-%d}", text]
    return "\n".join(lines)


class AnalystAgent:
    def __init__(self, model_key: str):
        self.model_key = model_key

    def base_messages(self, context: str | None, task: Task, question: str = "last_year",
                      base_rate: bool = False, view: str = "everything") -> list[dict]:
        """`context=None` asks the closed-book recall question."""
        fields = dict(as_of=task.as_of, ticker=task.ticker, period_end=task.period_end)
        if context is None:
            return [{"role": "user", "content": RECALL.format(**fields)}]
        if question == "analysts":
            system = SYSTEM_ANALYSTS.format(**fields)
            if base_rate:
                system = system.replace("Reply with JSON only:", BASE_RATE + "Reply with JSON only:")
            return [{"role": "system", "content": system},
                    {"role": "user", "content": context}]
        prior = task.known_prior_eps if task.known_prior_eps is not None else task.prior_year_eps
        shown = "figure withheld" if view == "words" else f"{prior:.2f}"
        return [{"role": "system", "content": SYSTEM.format(**fields, prior_eps=shown)},
                {"role": "user", "content": context}]

    def ask(self, llm: LLMClient, messages: list[dict], sample_idx: int = 0) -> Prediction:
        r = llm.complete(self.model_key, messages, sample_idx=sample_idx)
        d = parse_answer(r.text)
        p, recalled = d["probability_up"], d.get("recalled_eps")
        return Prediction(self.model_key, sample_idx, p, str(d.get("rationale", "")), p is not None,
                          r.cost_usd, r.text,
                          float(recalled) if isinstance(recalled, (int, float)) else None,
                          r.finish_reason)
