# Forward test: does adding AI improve forecasts made in advance?

Written on 31 December 2026, before any forecast was made.

**What is forecast.** For each of the 50 firms with an unreported quarter: will diluted EPS (GAAP,
split-adjusted) beat the same quarter a year earlier?

**Three forecasts, same firms, same day, all locked before results come out.**

| | How it is made |
|---|---|
| Regression | The tougher regression (eight predictors), fitted on every result published by that day |
| AI | gpt-oss-120b reading the same evidence as "everything" in result 6; two answers averaged |
| Blend | The plain average of the two. The weights are fixed at one half each and won't be tuned |

**Main question.** Does the blend have a lower Brier score than the regression alone? Yes only if the
whole 95% interval for the difference is below zero, clustered by firm and quarter.

**When it is answered.** After four seasons (about 170 forecasts), once every locked forecast has a
result. Scores are published every season, but they are progress reports, not answers.

**What this can and can't show.** In the past data the blend led by about 0.014. One season of about 44
firms would usually only reveal a gap of about 0.04, and four seasons about 0.03. So even if the past
gap is real, this test may well end in "no clear improvement". That would mean "not proven", not "no
improvement". Its value is an estimate that can't have been shaped by hindsight.

**Rules.**
- One forecast per firm per season. Locked files are never replaced.
- A forecast made on or after the day a firm's results came out is void.
- Models, prompts, predictors and weights stay the same for all four seasons. If the AI model is
  withdrawn, the test stops and is reported as unfinished.
- Every season is reported, whatever it shows.

**Second question, for background.** Is the AI alone better than the regression alone?
