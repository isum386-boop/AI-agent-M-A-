# Equity Research Agents

**Question:** does analysis from *different* LLMs (Claude, GPT, DeepSeek) forecast company
earnings better than the same model asked several times, and is any edge real or memorised?

## Hypotheses
1. **Diversity:** combining three different models (setup C) beats one model sampled three times (setup B).
2. **Disagreement signal:** forecasts are less accurate when the models disagree.
3. **Memorisation:** if a model does much better on outcomes before its training cutoff than
   after, its "skill" was partly memory.

## Design

| Setup | Who answers | Controls for |
|---|---|---|
| A | 1 model, 1 sample | baseline |
| B | 1 model, n samples | "is the gain just more samples?" |
| C | n different models, 1 each | the effect of model diversity |

Everything except the model is identical: context, prompt, temperature. Sample 0 is cached
and shared, so A is nested inside both B and C.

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
.venv/bin/pytest -q           # 11 tests, offline
.venv/bin/era download --tickers AAPL MSFT JPM --since 2015-01-01
.venv/bin/era tasks --tickers AAPL MSFT JPM --start 2018-01-01
.venv/bin/era run --setup A --models fake --name dry-run --limit 5   # free, offline model
.venv/bin/era score results/dry-run
```
Real models: fill `models.toml` (pinned model IDs, documented training cutoffs, prices), then
e.g. `era run --setup C --models claude gpt deepseek --name c-pilot --limit 20 --budget 3`.
Omit `--tickers` to use the 50-stock `universe.txt`.

## Layout
```
src/era/sec.py         SEC EDGAR download, MD&A + earnings-release extraction
src/era/store.py       point-in-time document store (the anti-leakage layer)
src/era/tasks.py       EPS history + prediction tasks
src/era/llm.py         one interface for all models: cache, log, budget guard
src/era/agents.py      single analyst agent (week 4: add specialists here)
src/era/experiment.py  setups A / B / C
src/era/scoring.py     Brier, baselines, leakage split, disagreement terciles
```

## Plan
- [x] Wk 0–2: repo, data pipeline, point-in-time store, scoring harness, tests
- [ ] Wk 2: fill `models.toml`; download the full universe; check data quality
- [ ] Wk 3: setup A on ~50 tasks; read 10 rationales by hand; fix the prompt
- [ ] Wk 4: specialist agents (filings, news, valuation tool, critic)
- [ ] Wk 5: full A / B / C runs plus leakage split
- [ ] Wk 6: write-up with results, limitations, one headline number

## Known limitations (put these in the write-up)
- Survivorship bias: `universe.txt` holds today's large caps.
- Q4 is skipped: firms report Q4 only inside annual figures in the 10-K.
- Class imbalance: in a smoke test, EPS rose year-on-year in 16 of 17 recent quarters, so
  the base-rate baseline is hard to beat. Report Brier skill against it, not raw accuracy.
- The 8-K press release is a proxy for earnings-call transcripts.
- Training cutoffs are as documented by providers; models may have seen some later data.
# AI-agent-M-A-
