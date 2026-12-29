# Do different AI models forecast better together?

[![tests](https://github.com/isum386-boop/AI-agent-M-A-/actions/workflows/tests.yml/badge.svg)](https://github.com/isum386-boop/AI-agent-M-A-/actions/workflows/tests.yml)

Four LLMs read a company's SEC filings and forecast whether next quarter's earnings per share
(EPS) will beat the same quarter last year. The experiment asks:

1. **Does working together help**, or does a model improve just as much by taking a second look?
2. **Does it help more when the models are different?**
3. **Do models from different labs share blind spots** (US vs Chinese, open vs closed weights)?
4. **Is any skill real**, or is the model remembering results it saw in training?

## Short answers

| Question | Answer so far |
|---|---|
| Does working together help? | **No clear benefit.** Debate was no better than simply taking a second look (240 tasks) |
| Does it help more when the models are different? | **No clear sign of it** |
| Can AI beat a simple regression? | **It depends on the question.** At "beat last year", four models after debate knew something the regression didn't. At "beat analysts", one model was clearly worse and added nothing clear |
| Do US and Chinese models share blind spots? | **All four models share a lot of them**, but country makes no clear difference |

## First result: a simple regression is hard to beat

Before asking whether AI can forecast earnings, it's worth knowing how far ordinary statistics
gets. A logistic regression on seven numbers from past filings forecast **1,716 quarterly
results from 2018 to 2026**, each time using only what had been published beforehand.

| | Brier score (lower is better) | Accuracy |
|---|---|---|
| **Regression** | **0.203** | **67.9%** |
| Persistence: a rise tends to follow a rise | 0.216 | 66.2% |
| How often this firm's EPS has risen | 0.238 | 60.8% |
| Always say "up" | – | 62.8% |
| Coin flip | 0.250 | 50% |

It beats persistence by 0.013 (95% interval 0.005 to 0.020, clustered by firm and quarter), and
its probabilities can be taken at face value: in the fifth of cases where it was most confident
it said 85% on average, and EPS rose 85% of the time.

![Effect of each predictor on the chance that EPS rises](docs/effects.svg)

![Brier score by year, regression against the simple rule](docs/by_year.svg)

- **What matters:** sales growth, recent earnings momentum, and how tough last year's quarter is
  to beat.
- **What didn't, against my expectations:** wider profit margins and how other firms are doing.
  Neither can be told apart from zero.
- **The design was fixed first.** Predictors and settings were chosen on data up to 2017 and
  [committed](https://github.com/isum386-boop/AI-agent-M-A-/commit/0245dea) before the 2018–2026
  test was run, once.
- **What it doesn't show:** that you could make money. Investors know these numbers too, so
  share prices should already reflect them.

Reproduce it for free: `era download --facts-only && era tasks && era model`.

## The experiment

```mermaid
flowchart LR
    F["SEC filings public<br/>before the quarter ends"] --> R0
    subgraph R0["Round 0: alone"]
        direction TB
        M1[Model 1] ~~~ M2[Model 2] ~~~ M3[Model 3]
    end
    R0 -->|"see each other's<br/>reasoning, names hidden"| D["Debate<br/>revise x 2"]
    R0 -->|"look again,<br/>see nobody"| P["Reflect (placebo)<br/>revise x 2"]
    D --> S["Compare with what<br/>the company reported"]
    P --> S
    R0 --> S
```

|  | Same model (Claude x 3) | Different models (all four) |
|---|---|---|
| **Alone** (round 0) | same_alone | diverse_alone |
| **Second look** (reflect) | same_reflect | diverse_reflect |
| **Together** (debate) | same_together | diverse_together |

- **Hearing from colleagues** = together − second look. Comparing with *alone* would credit
  teamwork for improvements that come from simply thinking twice.
- **Interaction**: is that effect bigger when the models are different?
- Round 0 is the same cached set of answers in both protocols, so every comparison is
  made on the same tasks from the same starting point.

### Models

| | Closed weights | Open weights |
|---|---|---|
| **US** | Claude Sonnet 5.5 (Anthropic) | gpt-oss-120b (OpenAI) |
| **China** | Qwen3.7-Max (Alibaba) | DeepSeek V4 Pro (DeepSeek) |

Each cell is a different lab, so a country effect and an open-vs-closed effect can be told
apart. Check any other line-up first: `era design --models ...` (no API calls).

Open-weight models only run on named US hosts. Qwen-Max can only be run by Alibaba, so its
prompts go there; every input is a public filing.

## Second result: who beats analysts?

"Beat last year" is a soft target. The one markets react to is **beating analysts' forecasts**.
The same kind of regression, on I/B/E/S estimates for the same 50 firms, forecast **1,745
quarterly results from 2018 to 2026**. Firms beat the median estimate **80%** of the time.

| | Brier score (lower is better) | Accuracy |
|---|---|---|
| **Regression** | **0.142** | **80.2%** |
| Persistence: a beat tends to follow a beat | 0.156 | 79.8% |
| Each firm's own record of beating analysts | 0.160 | 78.3% |
| Always say "beat" | – | 79.8% |
| Coin flip | 0.250 | 50% |

It beats each firm's own record by 0.018 (95% interval 0.008 to 0.027, clustered by firm and
quarter), which was the comparison fixed in advance. It also beats the toughest rule, persistence,
by 0.014 (0.007 to 0.020). Its value is in its probabilities: because
beats are so common, it is hardly more *accurate* than always saying "beat".

![Effect of each predictor on the chance of beating analysts](docs/consensus_effects.svg)

![Brier score by year, regression against the firm's own record](docs/consensus_by_year.svg)

- **Sales growth predicts beating last year but not beating analysts.** It was the strongest
  positive signal in the first result and is indistinguishable from zero here.
- **Two signals do nearly all the work:** the firm's recent record of beating analysts, and more
  analysts raising than lowering their estimates.
- **It is a little too cautious at the top.** In its two most confident fifths it said 85% and 88%;
  firms beat 92% of the time in both.
- **The design was fixed first**, and
  [committed](https://github.com/isum386-boop/AI-agent-M-A-/commit/99b7b63) before any I/B/E/S
  data had been seen.
- **What it doesn't show:** that you could trade on it. Share prices react to surprises relative
  to what investors expect, and investors know that most firms beat.

### Reproducing it (needs WRDS)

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

**The plan, fixed before seeing any data.** Eight predictors, the same penalty as above, tested on
every quarter from 2018. Main question: does it beat each firm's own record of beating analysts?
Six predictors come from the estimates. The other two, sales growth and earnings momentum, are a
test of the analysts: that information is public, so it shouldn't help.

## Third result: the AI lost, mostly because it was too gloomy

The regression sees a handful of numbers. An AI model can read the filing: the guidance, the tone,
the one-off items. gpt-oss-120b read the public filings behind **415 quarterly results** from
after its training ended, and forecast whether each firm would beat analysts.

| | Brier score (lower is better) | Average forecast | Ranking (0.5 = guessing) |
|---|---|---|---|
| **Regression** | **0.127** | 80% | **0.71** |
| Always say 83% (known only in hindsight) | 0.138 | 83% | 0.50 |
| Average of the two | 0.150 | 69% | 0.70 |
| AI alone | 0.212 | 57% | 0.60 |

- **The AI was clearly worse**, by 0.085 (95% interval 0.053 to 0.118). Averaging the two made the
  regression worse as well, by 0.024 (0.010 to 0.037).
- **Mostly because it was too gloomy.** Firms beat 83% of the time; the AI said 57% on average. That
  accounts for about four fifths of the gap. It could partly tell strong firms from weak ones, but
  less well than the regression: given one firm that beat and one that missed, it rated the right
  one higher 60% of the time, against 71%.
- **Whether it adds anything is undecided.** With the regression's forecast held fixed, an AI
  forecast one standard deviation higher meant a 3.3-point higher chance of a beat, but the
  interval runs from −0.8 to 7.4.
- **It's one model, asked once with one prompt.** gpt-oss was chosen because its training stopped
  in June 2024, which leaves enough unseen results to test on. A newer model might do better. The
  AI also wasn't told that firms usually beat, which the regression learns from past results.

### Can the gloom be fixed?

**Yes, but then little is left.** A small regression of what happened on what the AI said, fitted
only on its earlier forecasts, was used to correct the later ones (318 quarters):

| | Brier score |
|---|---|
| Regression | 0.128 |
| **AI, corrected** | **0.135** |
| Always predict the past beat rate | 0.137 |
| AI, as it came | 0.209 |

- **The correction closed about nine tenths of the gap.** The corrected AI can't be told apart from
  the regression on this sample (difference 0.007, 95% interval −0.017 to 0.032).
- **It can't be told apart from ignoring the AI either.** Predicting the past beat rate for every
  firm does as well (difference −0.002, −0.008 to 0.004). So there is no clear evidence that this
  model's reading of the filings was worth anything.
- **The sample is small.** 318 quarters can't settle differences this size in either direction.

**Telling the AI the base rate didn't work either.** In a second attempt on the same quarters, the
prompt added one sentence: roughly three quarters of large US firms beat (a public FactSet
average, not I/B/E/S data). The test for success was set beforehand: clear evidence that the AI
adds something. It failed.

| | First attempt | Told the base rate |
|---|---|---|
| Average forecast (83% actually beat) | 57% | 63% |
| Brier score, as it came | 0.212 | 0.188 |
| Ranking (0.5 = guessing) | 0.60 | 0.59 |
| Points it adds to the regression | +3.3 (−0.8 to 7.4) | +2.6 (−1.1 to 6.3) |
| Corrected, minus past beat rate | −0.002 (−0.008 to 0.004) | −0.000 (−0.006 to 0.005) |

The AI moved only about a third of the way towards the figure it was given, and got no better at
telling firms apart. The last row uses 318 quarters and the rest use 415.

### How the comparison works

`era link` asks three questions:

1. Is the AI a better forecaster than the regression?
2. Is the average of the two better than the regression alone?
3. **When the regression gives two firms the same chance, is the one the AI prefers more likely to
   succeed?** If so, the AI knows something the numbers miss, even if it is worse overall.

```mermaid
flowchart LR
    SEC["SEC filings<br/>(public)"] --> AI["AI model reads<br/>the text"] --> L["era link<br/>on your computer"]
    SEC --> R["Regression uses<br/>the numbers"] --> L
    W["I/B/E/S estimates<br/>(licensed)"] --> R
    W --> L
```

The AI never sees I/B/E/S data. It is asked whether a firm will beat analysts, but not what their
estimate is, and its answers are checked against the outcomes on your own computer. Only quarters
after its training data ends are counted. gpt-oss works best here: its training stopped in June
2024, which leaves about 450 quarters, for roughly $0.40.

```bash
uv run era download --since 2024-01-01 --contact your@email
```
```bash
uv run era run --setup A --models gpt_oss --question analysts --window unseen --name ai-analysts --budget 2
```
```bash
uv run era link ai-analysts
```

Use `--question last_year` for the other target. Several models can answer together with `--setup C`.

## Fourth result: teamwork made no clear difference

Four copies of gpt-oss, and four different models (gpt-oss, Llama 4, DeepSeek V3.1, Qwen3), forecast
whether EPS would beat last year on **240 quarterly results none of them can have seen**.

| Brier score (lower is better) | Alone | Second look | Debate |
|---|---|---|---|
| Four copies of gpt-oss | 0.168 | 0.163 | **0.162** |
| Four different models | 0.176 | 0.168 | 0.164 |
| The regression, for comparison | 0.193 | | |

| Effect (negative = better) | Size | 95% interval |
|---|---|---|
| Hearing from different models (**main question**) | −0.004 | −0.017 to 0.011 |
| Hearing from copies of itself | −0.001 | −0.015 to 0.013 |
| Extra benefit from being different (second question) | −0.003 | −0.018 to 0.013 |
| Mixing models without any discussion | +0.008 | −0.017 to 0.033 |

- **By the rule fixed beforehand, the answer to both questions is no.** Neither interval is wholly
  below zero.
- **That isn't proof of no effect.** The sample would usually only reveal an effect of 0.019 or
  more, so a small benefit could be hiding. A large one is unlikely.
- **The pilot flattered debate.** On the first 40 tasks the benefit looked nearly three times as big
  (0.010).
### Does the AI know something the regression doesn't?

At "beat last year", **yes**. On the same 240 quarters, using the four different models after debate:

| | Brier score | Ranking (0.5 = guessing) |
|---|---|---|
| AI | 0.164 | 0.82 |
| Average of the two | 0.171 | **0.84** |
| Regression | 0.193 | 0.76 |

With the regression's forecast held fixed, an AI forecast one standard deviation higher meant a
**17-point higher chance** of a rise (95% interval 8 to 27). Adding the AI to the regression
improved it by 0.022 (0.006 to 0.038). This comparison wasn't in the plan for the full run, and
all the data comes from seven quarters.

**A fairness check, because the regression had a blind spot.** The AI's prompt shows a firm's recent
EPS next to the figure it has to beat. The seven original predictors never compare those directly.
Adding that one comparison, chosen on data up to 2017 and
[committed](https://github.com/isum386-boop/AI-agent-M-A-/commit/db4092c) before being tried on later
years, cuts the regression's Brier score on 1,716 quarters from 0.203 to **0.190**. So part of the
AI's lead came from a number, not from reading. `era link teamwork-diverse-debate --tough` measures
how much is left.

### Do models from different countries make different mistakes?

For each pair: on quarters with the same outcome, do they lean the same way (0 = independent,
1 = identical)?

| Pair | Shared blind spots | 95% interval |
|---|---|---|
| DeepSeek + Qwen (both Chinese) | 0.66 | 0.54 to 0.77 |
| DeepSeek + Llama | 0.53 | 0.37 to 0.68 |
| DeepSeek + gpt-oss | 0.52 | 0.38 to 0.67 |
| Llama + Qwen | 0.49 | 0.29 to 0.68 |
| gpt-oss + Qwen | 0.40 | 0.21 to 0.59 |
| gpt-oss + Llama (both American) | 0.37 | 0.24 to 0.50 |

- **Every pair overlaps clearly.** Two models were both wrong 16% to 20% of the time; if their
  mistakes were unrelated it would be 6% to 8%.
- **Sharing a country makes no clear difference** (0.03 more overlap, −0.05 to 0.11). The two Chinese
  models overlap the most and the two American ones the least.

## The scores to beat

Brier score, lower is better. The right-hand column is the fair fight: quarters that ended after
every model's training data did.

| Benchmark | 1,716 tasks (2018–2026) | 57 tasks no model can have seen |
|---|---|---|
| Coin flip | 0.250 | 0.250 |
| How often any firm's EPS rose, past year | 0.238 | 0.210 |
| How often this firm's EPS has risen | 0.238 | 0.203 |
| Persistence | 0.216 | 0.204 |
| **Regression** | **0.203** | **0.169** |

`era score` compares every AI run with all of these.

## Keeping it honest

| Risk | What the code does |
|---|---|
| Seeing the future | Documents are filtered by SEC acceptance time (`store.py`). Forecasts are dated at quarter end, before results exist |
| Stock splits | Labels compare with last year's figure *as reprinted in the same filing*. Comparing first-reported figures says NVIDIA's EPS fell from 2.48 to 0.67 in 2024; it rose from 0.25 |
| Memorised results | `--window unseen` keeps only quarters after every model's training data ends. `--recall` asks each model for the figure with no documents. Live forecasts settle it |
| Overconfident error bars | Standard errors are clustered by firm and by quarter, because firms have bad quarters together |
| Too little data | Every effect reports `detectable`, the smallest true effect the sample would usually pick up |
| Mixed-up runs | Reusing a run name with different settings is refused |

## Quickstart

```bash
uv venv && uv pip install -e ".[dev]"
```
```bash
cp .env.example .env
```
Add an OpenRouter key (it covers all four models) and `SEC_USER_AGENT` to `.env`, then fetch data (about 10 minutes per year of filings):
```bash
source .venv/bin/activate
```
```bash
era download --since 2025-06-01
```
```bash
era tasks && era model && era baselines
```

**Try it free** with the offline stand-in model, or see the plan and cost of a real run:
```bash
era run --setup A --limit 5 --name practice && era score results/practice
```
```bash
era run --setup C --models claude gpt_oss qwen_max deepseek --protocol debate --window unseen --name diverse --dry-run
```

### The teamwork experiment
One command runs all four arms of the design above on the same tasks and explains the result:

```bash
uv run era teamwork --dry-run
```
```bash
uv run era teamwork
```

It compares four copies of gpt-oss with four different models, so both teams are the same size:

| | Lab | Released | Training ends |
|---|---|---|---|
| gpt-oss-120b | OpenAI (US) | Aug 2025 | Jun 2024 |
| Llama 4 Maverick | Meta (US) | Apr 2025 | Aug 2024 |
| DeepSeek V3.1 | DeepSeek (China) | Aug 2025 | Mar 2025 |
| Qwen3 235B | Alibaba (China) | Jul 2025 | Jun 2025 |

They were released within five months of each other, are all open-weight and US-hosted, and leave
about 250 quarters none of them can have seen. The default is a 40-task pilot; `--limit 0` uses
every task and keeps the pilot's. It costs about $0.04 a task.

The pilot settled nothing: debate among different models scored best (Brier 0.145, against 0.155
for a second look), but every effect's interval included zero. The full run is the fourth result
above.

**Plan for the full run, [fixed after the pilot and before the full run](https://github.com/isum386-boop/AI-agent-M-A-/commit/7a589b9):**
- Use every available task, once, with no change to the models, prompts or number of rounds. The
  pilot's 40 tasks are included.
- Main question: does debate among different models beat a second look? Yes only if the whole 95%
  interval is below zero.
- Second question: does debate help different models more than copies? Same rule.
- With about 240 tasks, effects much smaller than 0.015 will probably stay unclear. That would be
  reported as "too small to detect here", not as "no effect".

The newer balanced line-up in the table above (Claude, gpt-oss, Qwen-Max, DeepSeek V4) can be used
with `--models claude gpt_oss qwen_max deepseek`, but leaves only 57 unseen quarters.

### Live forecasts
Lock forecasts before companies report, and nobody can say the model remembered the answer.
```bash
era download --since 2026-06-01 && era tasks --upcoming
```
```bash
era run --setup C --models claude gpt_oss qwen_max deepseek --protocol debate --tasks data/upcoming.jsonl --name 2026q4 --budget 20
```
```bash
era lock 2026q4
```
Commit and push `forecasts/2026q4`: GitHub then records when the forecasts were made. Once
companies have reported:
```bash
era resolve 2026q4 && era score results/2026q4-resolved
```

### Other questions
| Command | Answers |
|---|---|
| `era score <run>` | Does it beat the baselines? Who changed their mind, and did the group follow the most confident or the most accurate? |
| `era errors <run>` | Do two models lean the same wrong way on tasks with the same outcome? |
| `era pairs --models ...` | Which pairs gain most from debating? |
| `era run --recall ...` | Which results has a model simply memorised? |

> `era errors` doesn't use plain error correlation. Every model's error contains the same
> outcome, so models guessing at random look 0.9 correlated. Removing the outcome first gives ≈ 0.

## Limitations
- **Small unseen sample.** 57 tasks from 3 quarters can only detect large effects. Each new
  earnings season adds about 45 more.
- **gpt-oss is a year older** than the other models, so a gap could be age rather than country
  or openness. Each cell is one model: describe differences, don't claim what causes them.
- **Undocumented cutoffs.** Alibaba and DeepSeek don't publish them, so release dates stand in.
- **Survivorship.** `universe.txt` lists today's large companies, so EPS rises more often than it
  would for a typical firm.
- **Q4 is derived** (full year minus nine months). Where companies also printed Q4, the
  up/down label matched in 299 of 301 cases.
- **One prompt.** Different debate wording could make models more or less willing to agree.
- **Two definitions of EPS.** Analysts forecast "street" EPS, which leaves out one-off items; the
  rest of the project uses the official GAAP figure.

## Code
```
src/era/sec.py         download filings, find press releases, extract the MD&A
src/era/store.py       only shows documents public before a date
src/era/tasks.py       EPS history, stock splits, Q4, labels, sampling
src/era/llm.py         one interface to every model: cache, retries, log, budget
src/era/agents.py      prompts and reading the answers
src/era/experiment.py  who answers x how they work together
src/era/teamwork.py    the whole teamwork experiment behind one command
src/era/features.py    the seven predictors, from filings made before the forecast date
src/era/regression.py  the no-AI benchmark: walk-forward logistic regression
src/era/consensus.py   the beat-the-analysts target, run on your own computer
src/era/link.py        does the AI add anything to the regression?
src/era/charts.py      the charts
src/era/stats.py       clustered standard errors
src/era/scoring.py     baselines, skill, memorisation, debate analysis, the 2x2
src/era/diversity.py   shared blind spots; pairwise debates; line-up check
src/era/live.py        lock forecasts, then mark them
```
