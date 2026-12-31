# Do AI models forecast company earnings better together?

[![tests](https://github.com/isum386-boop/AI-agent-equity/actions/workflows/tests.yml/badge.svg)](https://github.com/isum386-boop/AI-agent-equity/actions/workflows/tests.yml)

Testing whether AI reads SEC filings well enough to improve earnings forecasts, for 50 large US companies.
Every forecast uses only what was public before the quarter ended.

## Two different questions

The results below look contradictory unless you know which one is being asked:

| | **EPS against last year** | **EPS against analysts** |
|---|---|---|
| Question | Will earnings per share beat the same quarter a year ago? | Will it beat what Wall Street analysts expect? |
| Already allows for public news? | No. The target is an old number | Yes. Analysts have read the same filings |
| How often the answer is yes | 63% | 80% |
| Results | 1, 4, 5 and 6 | 2 and 3 |

## Results at a glance

| | Target | Finding |
|---|---|---|
| 1 | Last year | A simple regression beats rules of thumb |
| 2 | Analysts | So does a regression here, but sales growth stops helping |
| 3 | Analysts | An AI reading the filings **added nothing clear** |
| 4 | Last year | AI models that debated did **no better** than ones that took a second look alone |
| 5 | Last year | AI **knew something the regression didn't**, though it wasn't clearly the better forecaster |
| 6 | Last year | With every number removed, the **words** of the filings still carried information |

**In short:** AI got something useful out of filings when the target was last year's number, and nothing clear
when the target already reflected analysts' reading of them.

**Check it yourself, free, without an AI key:** `uv run era rebuild` remakes every table from the published forecasts.
[Headline tables](replication/HEADLINES.md) · [Forecasts](replication/forecasts) ·
[Manifest: models, settings, costs](replication/MANIFEST.json) · [Forward test plan](forecasts/PLAN.md)
<!-- pending -->*(The AI forecast files for results 3 to 6 are being uploaded.)*

Scores are **Brier scores**: the average squared gap between the forecast probability and what
happened. Lower is better, and a coin flip scores 0.250. Brackets show 95% intervals, clustered by
firm and by quarter.

## 1. Against last year: a simple regression beats the rules of thumb

A logistic regression on seven numbers from past filings forecast whether EPS would beat the same
quarter last year, for **1,716 results from 2018 to 2026**.

| | Brier | Accuracy |
|---|---|---|
| **Regression** | **0.203** | **67.9%** |
| Persistence: a rise tends to follow a rise | 0.216 | 66.2% |
| How often this firm's EPS has risen | 0.238 | 60.8% |
| Always say "up" | – | 62.8% |

It beats persistence by 0.013 (0.005 to 0.020). In the fifth of cases where it was most confident it
said 85% on average, and EPS rose 85% of the time.

![Effect of each predictor on the chance that EPS rises](docs/effects.svg)

![Brier score by year, regression against the simple rule](docs/by_year.svg)

Predictors and settings were chosen on data up to 2017 and
[committed](https://github.com/isum386-boop/AI-agent-equity/commit/0245dea) before the 2018–2026 test.

## 2. Against analysts: predictable too, but by different things

The same kind of regression, on I/B/E/S estimates, forecast who would beat the median analyst
estimate, for **1,745 results from 2018 to 2026**. Firms beat it 80% of the time.

| | Brier | Accuracy |
|---|---|---|
| **Regression** | **0.142** | 80.2% |
| Persistence: a beat tends to follow a beat | 0.156 | 79.8% |
| Each firm's own record of beating analysts | 0.160 | 78.3% |
| Always say "beat" | – | 79.8% |

It beats each firm's own record by 0.018 (0.008 to 0.027), the comparison fixed in advance, and
persistence by 0.014 (0.007 to 0.020). Its value is in its probabilities: it is hardly more
*accurate* than always saying "beat".

![Effect of each predictor on the chance of beating analysts](docs/consensus_effects.svg)

![Brier score by year, regression against the firm's own record](docs/consensus_by_year.svg)

- **Sales growth predicts beating last year, but not beating analysts.**
- **Two signals do nearly all the work:** the firm's recent record of beating analysts, and more
  analysts raising than lowering their estimates.
- **It is a little too cautious at the top.** In its two most confident fifths it said 85% and 88%;
  firms beat 92% of the time in both.

The design was [committed](https://github.com/isum386-boop/AI-agent-equity/commit/99b7b63) before any
I/B/E/S data had been seen.

## 3. Against analysts: one AI model added nothing clear

gpt-oss-120b read the public filings behind **415 results** from after its training ended. It was
asked whether each firm would beat analysts, without being told their estimate.

| | Brier | Average forecast (83% beat) | Ranking (0.5 = guessing) |
|---|---|---|---|
| **Regression** | **0.127** | 80% | **0.71** |
| AI | 0.212 | 57% | 0.60 |
| AI, told that three quarters of firms usually beat | 0.188 | 63% | 0.59 |

*Ranking: given one firm that beat and one that missed, how often the right one got the higher forecast.*

- **It was far too gloomy**, which explains about four fifths of the gap.
- **Correcting the gloom left little.** Adjusted using its own earlier forecasts, it scored 0.135 on
  318 later results. Always predicting the past beat rate scored 0.137.
- **Holding the regression fixed, it added 3 points (−1 to 7)**, which could be nothing. Telling it
  the base rate, a second attempt on the same results, didn't change that (3 points, −1 to 6).

## 4. Against last year: debate gave no clear benefit

Two teams of four forecast whether EPS would beat last year, for **240 results none of the models can
have seen**. Each team answered alone, then either took a **second look** (seeing nobody else's
answer) or **debated** (seeing the others' reasoning, names hidden).

```mermaid
flowchart LR
    F["Filings public before<br/>the quarter ends"] --> A["Everyone<br/>answers alone"]
    A -->|"see the others'<br/>reasoning"| D["Debate"]
    A -->|"see nobody"| P["Second look<br/>(placebo)"]
    D --> S["Compare with<br/>what happened"]
    P --> S
```

| Brier | Alone | Second look | Debate |
|---|---|---|---|
| Four copies of gpt-oss | 0.168 | 0.163 | **0.162** |
| Four different models | 0.176 | 0.168 | 0.164 |

| Effect of debate, compared with a second look (negative = better) | |
|---|---|
| Among different models (**main question**) | −0.004 (−0.017 to 0.011) |
| Among copies of one model | −0.001 (−0.015 to 0.013) |
| Extra benefit from being different (**second question**) | −0.003 (−0.018 to 0.013) |

- **By the [rule fixed beforehand](https://github.com/isum386-boop/AI-agent-equity/commit/7a589b9), the
  answer to both questions is no:** neither interval is wholly below zero.
- **That isn't proof of no effect.** The test would usually only reveal an effect of 0.019 or more.
- **A 40-task pilot made debate look nearly three times better than it was.** Those tasks are
  included in the 240.

| Model | Lab | Released | Training ends | Brier alone |
|---|---|---|---|---|
| gpt-oss-120b | OpenAI (US) | Aug 2025 | Jun 2024 | 0.178 |
| Llama 4 Maverick | Meta (US) | Apr 2025 | Aug 2024 | 0.200 |
| DeepSeek V3.1 | DeepSeek (China) | Aug 2025 | Mar 2025 | 0.185 |
| Qwen3 235B | Alibaba (China) | Jul 2025 | Jun 2025 | 0.200 |

They were chosen because they are similar in age and leave enough unseen results. Training cutoffs
are as listed by OpenRouter.

### Why debate had little to work with
On quarters with the same outcome, every pair of models tended to lean the same way (overlap of 0.37
to 0.66, where 0 is unrelated and 1 is identical). Two models were both wrong 16% to 20% of the
time; unrelated mistakes would give 6% to 8%. **Sharing a country made no clear difference** (0.03 more
overlap, −0.05 to 0.11).

## 5. Against last year: AI knew something the regression didn't

On the same 240 results, the four different models after debate:

| | Brier | Ranking |
|---|---|---|
| **AI** | **0.164** | 0.82 |
| Average of the AI and the tougher regression | 0.166 | **0.83** |
| Tougher regression | 0.180 | 0.79 |
| Original regression | 0.193 | 0.76 |

The **tougher regression** is a fairness check. The AI's prompt shows recent EPS next to the figure to
beat, and the original predictors never compared the two. Adding that one number, chosen on data up
to 2017 and [committed](https://github.com/isum386-boop/AI-agent-equity/commit/db4092c) before being
tried on later years, improved the regression from 0.203 to 0.190 on all 1,716 results.

- **The AI still added information.** Between two firms the tougher regression rated equally, the one
  the AI preferred by one standard deviation was 15 points more likely to see EPS rise (5 to 26).
- **But nearly half its lead was that one number.** Against the tougher regression the lead falls
  from 0.029 to 0.016 (−0.012 to 0.044), so the AI can no longer be called the better forecaster.
- **It wasn't one of the two planned questions**, and all 240 results come from seven quarters. Result 6
  checks it on earlier quarters that hadn't been used. Four copies of gpt-oss answering alone (0.168)
  weren't clearly better than even the original regression (by 0.025, −0.012 to 0.061).

## 6. Against last year: the AI is reading, not just doing arithmetic

gpt-oss answered the same question, will EPS beat last year, from three versions of the evidence, for
**426 results over 11 quarters** from after its training ended.

| What the AI saw | Brier | Ranking |
|---|---|---|
| **Everything** | **0.169** | **0.81** |
| Numbers only: past EPS, no filings | 0.185 | 0.78 |
| Words only: the filings with every digit and table removed, and no EPS | 0.201 | 0.72 |
| *Tougher regression, for comparison* | *0.181* | *0.81* |
| *Past share of rises, for comparison* | *0.237* | *0.48* |

In "words only", *sales rose 12% to $4.1 billion* becomes *sales rose [number] to [number] billion*.

Both questions were
[fixed beforehand](https://github.com/isum386-boop/AI-agent-equity/commit/7117d10), and both answers are
**yes**:

1. **Do words alone tell us something the numbers don't? Yes.** Between two firms the tougher
   regression rated equally, the one whose words the AI rated one standard deviation higher was
   **9 points** more likely to see EPS rise (4 to 15).
2. **Do the filings make the AI's forecasts better? Yes.** Adding them to the numbers improved its
   score by 0.016 (0.001 to 0.031). That interval only just excludes zero.

- **Words alone are the weakest version.** They add to the numbers; they don't replace them.
- **Result 5 held up on new data.** On 186 results from quarters not used before, the AI with everything
  added 16 points to the tougher regression (4 to 27). This was a check, not a planned question.
- **It still isn't clearly a better forecaster than the regression on its own.** What it offers is
  information to combine with one.
- **It doesn't say which words matter**, and it is one model with one prompt.
- **Every available case is included.** An earlier version of this page reported the first 399 to be
  finished; the last 27 left both answers unchanged.

## How much hangs on a few quarters?

Results 4 to 6 rest on seven to eleven quarters. [The headline tables](replication/HEADLINES.md) show each
estimate again with the 40-task pilot left out, with one quarter left out at a time, and quarter by
quarter. They also compare the 27 cases finished last for result 6 with the first 399.

## Next: a forward test

Every result so far looks back. `era live` locks three forecasts for the same firms on the same day,
**before** they report: the tougher regression, the AI, and a plain average of the two. The question is
the practical one: does adding AI improve the probabilities you would actually publish?
[The plan](forecasts/PLAN.md) was written before any forecast was made.

## Keeping it honest

| Risk | What the code does |
|---|---|
| Seeing the future | Documents are filtered by SEC acceptance time (`store.py`). Forecasts are dated at quarter end, before results exist |
| Stock splits | Labels compare with last year's figure *as reprinted in the same filing*. Comparing first-reported figures says NVIDIA's EPS fell from 2.48 to 0.67 in 2024; it rose from 0.25 |
| Memorised results | `--window unseen` keeps only quarters after every model's training data ends. `--recall` can ask a model for the figure with no documents |
| Overconfident error bars | Standard errors are clustered by firm and by quarter, because firms have bad quarters together |
| Too little data | Every effect reports `detectable`, the smallest true effect the sample would usually pick up |
| Mixed-up runs | Reusing a run name with different settings is refused |

Every comparison between AI and the regression that was run is reported above, including the ones that
found nothing. A repeat with a stronger commercial model (GPT-4.1) was planned but not run.

## Limitations
- **It doesn't show you could make money.** Forecasts were never compared with share prices, which
  should already reflect much of this.
- **Eleven quarters of AI results** at beating last year, and ten at beating analysts. A different
  stretch of the economy could look different.
- **Older, open-weight AI models.** Newer ones have too few results they can't have seen. The code
  can also run a newer line-up (Claude, Qwen-Max and others), but that hasn't been done.
- **50 of today's large companies**, so firms that shrank or failed are missing, and EPS rises more
  often than it would for a typical firm.
- **One prompt.** Different wording could make models more or less willing to change their minds.
- **Q4 is derived** (full year minus nine months). Where companies also printed Q4, the up/down label
  matched in 299 of 301 cases.
- **Two definitions of EPS.** Analysts forecast "street" EPS, which leaves out one-off items; results
  1, 4 and 5 use the official GAAP figure.

## Technical setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone this repository.

### Rebuild the published results
Free, offline, a few seconds. It checks every file against the manifest first:

```bash
uv run era rebuild
```

[`replication/`](replication) holds every probability each AI model gave, the regressions' forecasts, and the
settings, hosts, dates and costs of each run. I/B/E/S data is licensed, so results 2 and 3 are
published as averages, and the AI's answers about analysts come without the outcomes.

### Refit the regression from SEC data
Free, a few minutes:

```bash
uv run era download --facts-only --contact your@email
```
```bash
uv run era tasks
```
```bash
uv run era model
```

### Rerun the AI experiments
Copy `.env.example` to `.env`, add an [OpenRouter](https://openrouter.ai) key, and download the filings
(about 10 minutes per year):

```bash
uv run era download --since 2025-01-01 --contact your@email
```
```bash
uv run era teamwork --dry-run
```
```bash
uv run era teamwork
```

The last command runs a 40-task pilot (about $1.50). `--limit 0 --budget 10` runs every task, for about
$9 in total. If it stops, run it again and it carries on. Then, for free:

| Command | Answers |
|---|---|
| `uv run era link teamwork-diverse-debate --tough` | Does the AI add anything to the tougher regression? |
| `uv run era errors results/teamwork-diverse-debate` | Do the models make the same mistakes? |

### Reading or arithmetic?
Needs filings since 2024 and `uv run era model`. About $2:

```bash
uv run era reading --dry-run
```
```bash
uv run era reading
```

### The forward test
Costs about $0.15 a season. Run it after a quarter ends and before companies report:

```bash
uv run era live 2026q4 --contact your@email
```
```bash
uv run era live-score --contact your@email
```

### Beating analysts (needs WRDS)

> **Keep the data on your own computer.** WRDS bans sharing it and
> [loading it into generative AI tools](https://wrds-www.wharton.upenn.edu/pages/about/ai-policy-on-chatgpt-and-other-generative-ai-tools/).
> Don't upload the file to a chatbot or open it with an AI coding tool. Git ignores it, `era run`
> refuses to send it to a model, and `era consensus` prints and saves averages only.

1. In WRDS, open **I/B/E/S → Summary History → Summary Statistics** (the adjusted file, not
   "unadjusted"). Your library can tell you whether I/B/E/S is in its subscription.
2. Fill in the form:

   | Field | Choose |
   |---|---|
   | Date variable | STATPERS, from January 2009 to the latest offered |
   | Company codes | Official Ticker; upload [`wrds_codes.txt`](wrds_codes.txt) |
   | I/B/E/S universe | US File |
   | Measures | Earnings Per Share (EPS) only |
   | Forecast period (FPI) | Quarter 1 (6) and Quarter 2 (7) |
   | Variables | oftic, ticker, fpedats, statpers, fiscalp, numest, numup, numdown, medest, stdev, curcode, actual, anndats_act |
   | Output | CSV, dates as YYYY-MM-DD |

3. Save it as `data/ibes.csv`, then:

```bash
uv run era consensus --check
```
```bash
uv run era download --facts-only --contact your@email
```
```bash
uv run era consensus
```

The first command describes the file without showing any of its values, and says what to fix.

To ask an AI model the same question from public filings only (about $0.50), download filings since
2024 and run:

```bash
uv run era run --setup A --models gpt_oss --question analysts --window unseen --name ai-analysts --budget 2
```
```bash
uv run era link ai-analysts
```

## Code
```
src/era/sec.py         download filings, find press releases, extract the MD&A
src/era/store.py       only shows documents public before a date
src/era/tasks.py       EPS history, stock splits, Q4, labels, sampling
src/era/llm.py         one interface to every model: cache, retries, log, budget
src/era/agents.py      prompts and reading the answers
src/era/experiment.py  who answers x how they work together
src/era/teamwork.py    the whole teamwork experiment behind one command
src/era/reading.py     is the AI reading the filings, or doing arithmetic?
src/era/features.py    the predictors, from filings made before the forecast date
src/era/regression.py  the no-AI benchmark: walk-forward logistic regression
src/era/consensus.py   the beat-the-analysts target, run on your own computer
src/era/link.py        does the AI add anything to the regression?
src/era/charts.py      the charts
src/era/stats.py       clustered standard errors
src/era/scoring.py     baselines, skill, memorisation, debate analysis, the 2x2
src/era/diversity.py   shared blind spots; pairwise debates; line-up check
src/era/live.py        the forward test: lock forecasts, then score them
src/era/replication.py publish the forecasts, and rebuild the results from them
src/era/robustness.py  leave out the pilot, or one quarter at a time
```
