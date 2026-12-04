# Equity Research Agents

**Question:** when LLMs (Claude, gpt-oss, Qwen-Max, DeepSeek) forecast company earnings, does
*working together* help, and does it help more when the models are *different*? Do models
from different labs (US vs Chinese, closed vs open weights) have different blind spots?

## Design: a 2x2 experiment

|  | Same model (setup B: Claude x 3) | Different models (setup C: all four below) |
|---|---|---|
| **Alone** (debate round 0) | same_alone | diverse_alone |
| **Together** (after R debate rounds) | same_together | diverse_together |

**Debate protocol:** each analyst first answers alone (round 0). In each later round, it sees
the other analysts' estimates and reasoning, anonymised and shuffled, and may revise.
Round 0 is byte-for-byte the independent run (shared cache), so the alone/together
comparison is paired on the same tasks.

Effects reported by `era compare`, with 95% bootstrap intervals:
- **working together**, same model: same_together − same_alone
- **working together**, different models: diverse_together − diverse_alone
- **diversity, working alone**: diverse_alone − same_alone
- **interaction**: does working together help *more* when the models are different?

How the group changed its mind (`era score` → `debate`):
- **flips:** forecasts that went from wrong to right, and from right to wrong
- **herding:** when the most confident analyst wasn't the most accurate, which did the group follow?
- **by model:** who revises most, and whether revising helps
- **memorisation:** each model's round-0 accuracy before vs after its training cutoff

## Different labs, different blind spots?

A balanced 2x2 line-up, with a different lab in every cell:

| | Closed weights | Open weights |
|---|---|---|
| **US** | Claude (Anthropic) | gpt-oss (OpenAI, via a Western host) |
| **CN** | Qwen-Max (Alibaba) | DeepSeek (via a Western host) |

So the six pairs split evenly: 2 share a country (but not weights), 2 share weights (but not a
country), 2 share nothing. That separates a country effect from an open-vs-closed effect,
which a line-up with all US models closed and all CN models open cannot do. Every pair is from
different labs, so "same country" never just means "same lab".
Check any line-up first (no API calls): `era design --models claude gpt_oss qwen_max deepseek`.
GPT and open Qwen remain in `models.toml` as optional extras.

Qwen-Max has closed weights, so no Western host can run it and prompts go to Alibaba Cloud.
Acceptable here because every input is a public SEC filing; say so in the write-up.

**`era errors <run>`** (no API calls): for every pair of models answering alone, the
**shared error correlation**: on tasks with the same outcome, do they lean the same way?
Near 1 = same blind spots, so averaging gains little. It then compares same-group pairs
with cross-group pairs, by country and by weights separately.

> Why not plain error correlation? Each error is forecast − outcome, so every model's error
> contains the same outcome term. In testing, independent *random* models showed 0.9 raw
> error correlation. The shared measure removes the outcome first (random models: ≈ 0).

**`era pairs --models claude gpt_oss qwen_max deepseek`**: debates every pair (6 pairs) on the same
tasks, then asks whether pairs with fewer shared blind spots gain more from working together.
Round 0 is reused from cache, so only the debate rounds cost money.

**Caution:** balancing separates country from weights, but each cell is still one model, and
models also differ in size, training data and cutoff. Describe US vs CN and open vs closed;
don't claim either causes a gap. `era` warns when two labels split the models identically.

Context, prompt and temperature are identical across all cells. Debate uses about
(R+1)x the calls, so also run independent setup B with `--samples` set to match (compute-matched control).

**Target (free data):** will quarter *q*'s diluted EPS beat the same quarter last year?
Upgrade: with I/B/E/S via WRDS (check Durham library access), switch to "beat consensus".

## Point-in-time rules (enforced in code, tested)
- Every document has `available_at` = SEC acceptance timestamp. The store returns only documents
  public strictly before `as_of` (`src/era/store.py`).
- EPS history uses the **first-reported** figure, never later restatements (`src/era/tasks.py`).
- `as_of` = quarter end; a task is rejected if its target was filed on or before `as_of`.
- Baselines obey the same rules (`src/era/scoring.py`).

## Quickstart
```bash
uv venv && uv pip install -e ".[dev]"
cp .env.example .env          # add SEC_USER_AGENT and API keys
.venv/bin/pytest -q           # 26 tests, offline
.venv/bin/era download --tickers AAPL MSFT JPM --since 2015-01-01
.venv/bin/era tasks --tickers AAPL MSFT JPM --start 2018-01-01
.venv/bin/era run --setup A --models fake --name dry-run --limit 5   # free, offline model
.venv/bin/era score results/dry-run
```
Real models: fill `models.toml` (pinned model IDs, documented training cutoffs, prices), then
run the 2x2 on the same tasks:
```bash
era run --setup B --models claude --protocol debate --rounds 2 --name same --limit 20 --budget 5
era run --setup C --models claude gpt_oss qwen_max deepseek --protocol debate --rounds 2 --name diverse --limit 20 --budget 5
era compare --same results/same --diverse results/diverse
era errors results/diverse
era pairs --models claude gpt_oss qwen_max deepseek --rounds 2 --limit 20 --budget 10
```
Omit `--tickers` to use the 50-stock `universe.txt`.

## Layout
```
src/era/sec.py         SEC EDGAR download, MD&A + earnings-release extraction
src/era/store.py       point-in-time document store (the anti-leakage layer)
src/era/tasks.py       EPS history + prediction tasks
src/era/llm.py         one interface for all models: cache, log, budget guard
src/era/agents.py      single analyst agent (week 4: add specialists here)
src/era/experiment.py  setups A / B / C; independent and debate protocols
src/era/scoring.py     Brier, baselines, leakage split, debate analysis, 2x2 comparison
src/era/diversity.py   shared blind spots between models; pairwise debate comparison
```

## Plan
- [x] Wk 0–2: repo, data pipeline, point-in-time store, scoring harness, tests
- [ ] Wk 2: fill `models.toml`; download the full universe; check data quality
- [x] Debate protocol, herding analysis, 2x2 comparison
- [x] Qwen; shared-blind-spot analysis; pairwise debates grouped by lab and weights
- [x] Balanced line-up (US/CN x closed/open), `era design` check
- [ ] Wk 3: setup A on ~50 tasks; read 10 rationales by hand; fix the prompt
- [ ] Wk 4: 2x2 debate pilot (20 tasks); read the debate transcripts in `llm_calls.jsonl`
- [ ] Wk 5: full 2x2 run, compute-matched control, leakage split
- [ ] Wk 6: write-up with results, limitations, one headline number

## Known limitations (put these in the write-up)
- Survivorship bias: `universe.txt` holds today's large caps.
- Q4 is skipped: firms report Q4 only inside annual figures in the 10-K.
- Class imbalance: in a smoke test, EPS rose year-on-year in 16 of 17 recent quarters, so
  the base-rate baseline is hard to beat. Report Brier skill against it, not raw accuracy.
- The 8-K press release is a proxy for earnings-call transcripts.
- Training cutoffs are as documented by providers; models may have seen some later data.
- Debate prompt wording is a design choice that can encourage or discourage agreement; report it.
- Models in debate are anonymised, but they may still recognise each other's writing style.
- One model per cell: US vs CN and open vs closed are separated, but each still rests on
  two models, and size, data and cutoff differ (see above).
- Shared blind spots need many tasks: with 28 tasks the 95% range is about ±0.4.
