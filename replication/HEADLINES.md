# Headline results, rebuilt from the published forecasts

Made by `uv run era rebuild`. Don't edit by hand. Lower Brier scores are better; brackets are 95% intervals clustered by firm and quarter.

## 1. EPS against last year: the regressions

| Forecast | Brier | Accuracy |
|---|---|---|
| Tougher regression | 0.1900 | 71.5% |
| Regression | 0.2030 | 67.9% |
| Persistence: a rise tends to follow a rise | 0.2158 | 66.2% |
| The firm's own record | 0.2377 | 60.8% |
| All firms' past year | 0.2380 | 61.9% |

Regression minus persistence: -0.0128 (-0.0203 to -0.0053)  
Tougher regression minus regression: -0.0130 (-0.0192 to -0.0069)

## 2. EPS against analysts: the regression (averages only)

| Forecast | Brier | Accuracy |
|---|---|---|
| Regression | 0.1424 | 80.2% |
| Persistence: a beat tends to follow a beat | 0.1560 | 79.8% |
| The firm's own record | 0.1601 | 78.3% |
| All firms' past year | 0.1621 | 79.8% |
| Coin flip | 0.2500 | 20.2% |
