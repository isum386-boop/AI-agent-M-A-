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

## 3. EPS against analysts: gpt-oss (averages only)

| Forecast | Brier |
|---|---|
| regression | 0.1266 |
| AI | 0.2118 |
| average of the two | 0.1504 |

Points the AI adds to the regression: +3.3 (-0.8 to 7.4)

## 3. EPS against analysts: gpt-oss, told how often firms beat (averages only)

| Forecast | Brier |
|---|---|
| regression | 0.1266 |
| AI | 0.1876 |
| average of the two | 0.1434 |

Points the AI adds to the regression: +2.6 (-1.1 to 6.3)

## 4. EPS against last year: teamwork (240 tasks)

| Brier | Alone | Second look | Debate |
|---|---|---|---|
| Four copies | 0.1679 | 0.1625 | 0.1615 |
| Four different models | 0.1759 | 0.1676 | 0.1642 |

Hearing from different models: -0.0035 (-0.0174 to +0.0105)  
Hearing from copies: -0.0009 (-0.0152 to +0.0133)  
Extra benefit from being different: -0.0025 (-0.0180 to +0.0130)

### Does result 4 hang on the pilot, or on one quarter?

**Debate minus second look, different models**

| Forecasts used | Tasks | Effect |
|---|---|---|
| **Everything** | 240 | -0.0035 (-0.0174 to +0.0105) |
| Pilot only (first 40) | 40 | -0.0097 (-0.0360 to +0.0166) |
| **Without the pilot** | 200 | -0.0022 (-0.0210 to +0.0166) |
| Without 2025Q2 | 234 | -0.0031 (-0.0180 to +0.0119) |
| Without 2025Q3 | 193 | -0.0009 (-0.0185 to +0.0167) |
| Without 2025Q4 | 194 | -0.0048 (-0.0197 to +0.0101) |
| Without 2026Q1 | 192 | -0.0053 (-0.0210 to +0.0104) |
| Without 2026Q2 | 195 | -0.0044 (-0.0227 to +0.0139) |
| Without 2026Q3 | 194 | -0.0027 (-0.0171 to +0.0117) |
| Without 2026Q4 | 238 | -0.0033 (-0.0180 to +0.0115) |

| Quarter on its own | Tasks | Average effect |
|---|---|---|
| 2025Q2 | 6 | -0.0195 |
| 2025Q3 | 47 | -0.0140 |
| 2025Q4 | 46 | +0.0021 |
| 2026Q1 | 48 | +0.0039 |
| 2026Q2 | 45 | +0.0005 |
| 2026Q3 | 46 | -0.0066 |
| 2026Q4 | 2 | -0.0269 |

**Extra benefit from being different**

| Forecasts used | Tasks | Effect |
|---|---|---|
| **Everything** | 240 | -0.0025 (-0.0180 to +0.0130) |
| Pilot only (first 40) | 40 | -0.0167 (-0.0393 to +0.0060) |
| **Without the pilot** | 200 | +0.0003 (-0.0181 to +0.0187) |
| Without 2025Q2 | 234 | -0.0019 (-0.0187 to +0.0149) |
| Without 2025Q3 | 193 | -0.0028 (-0.0233 to +0.0177) |
| Without 2025Q4 | 194 | -0.0052 (-0.0241 to +0.0138) |
| Without 2026Q1 | 192 | -0.0072 (-0.0236 to +0.0092) |
| Without 2026Q2 | 195 | +0.0001 (-0.0195 to +0.0196) |
| Without 2026Q3 | 194 | +0.0015 (-0.0138 to +0.0169) |
| Without 2026Q4 | 238 | -0.0023 (-0.0189 to +0.0143) |

| Quarter on its own | Tasks | Average effect |
|---|---|---|
| 2025Q2 | 6 | -0.0266 |
| 2025Q3 | 47 | -0.0012 |
| 2025Q4 | 46 | +0.0086 |
| 2026Q1 | 48 | +0.0163 |
| 2026Q2 | 45 | -0.0137 |
| 2026Q3 | 46 | -0.0196 |
| 2026Q4 | 2 | -0.0237 |

## 5. EPS against last year: AI against the regressions

| Compared with | AI Brier | Regression Brier | Points the AI adds |
|---|---|---|---|
| Regression | 0.1642 | 0.1928 | +17.4 (8.0 to 26.8) |
| Tougher regression | 0.1642 | 0.1800 | +15.2 (4.6 to 25.8) |

## 6. EPS against last year: reading or arithmetic (426 tasks)

| What the AI saw | Brier | Ranking |
|---|---|---|
| Everything | 0.1691 | 0.812 |
| Numbers only | 0.1850 | 0.782 |
| Words only | 0.2008 | 0.719 |
| Tougher regression | 0.1808 | 0.807 |
| Past share of rises | 0.2365 | 0.483 |

1. Points that words alone add: +9.2 (3.8 to 14.7), **yes**  
2. Everything minus numbers: -0.0159 (-0.0309 to -0.0009), **yes**

### Does result 6 hang on one quarter?

**Points that words alone add**

| Forecasts used | Tasks | Points |
|---|---|---|
| **Everything** | 426 | +9.2 (3.8 to 14.7) |
| Without 2024Q2 | 420 | +9.1 (3.6 to 14.6) |
| Without 2024Q3 | 379 | +8.9 (2.6 to 15.1) |
| Without 2024Q4 | 381 | +9.3 (2.6 to 15.9) |
| Without 2025Q1 | 378 | +9.9 (3.9 to 16.0) |
| Without 2025Q2 | 380 | +8.2 (2.8 to 13.6) |
| Without 2025Q3 | 379 | +8.7 (2.9 to 14.4) |
| Without 2025Q4 | 380 | +8.6 (2.6 to 14.6) |
| Without 2026Q1 | 378 | +8.5 (2.8 to 14.2) |
| Without 2026Q2 | 381 | +10.4 (4.6 to 16.1) |
| Without 2026Q3 | 380 | +10.5 (4.9 to 16.1) |
| Without 2026Q4 | 424 | +9.4 (3.8 to 15.0) |

**Everything minus numbers**

| Forecasts used | Tasks | Effect |
|---|---|---|
| **Everything** | 426 | -0.0159 (-0.0309 to -0.0009) |
| Without 2024Q2 | 420 | -0.0146 (-0.0295 to +0.0002) |
| Without 2024Q3 | 379 | -0.0173 (-0.0331 to -0.0014) |
| Without 2024Q4 | 381 | -0.0180 (-0.0355 to -0.0004) |
| Without 2025Q1 | 378 | -0.0136 (-0.0300 to +0.0027) |
| Without 2025Q2 | 380 | -0.0149 (-0.0321 to +0.0022) |
| Without 2025Q3 | 379 | -0.0136 (-0.0300 to +0.0027) |
| Without 2025Q4 | 380 | -0.0159 (-0.0306 to -0.0012) |
| Without 2026Q1 | 378 | -0.0169 (-0.0332 to -0.0007) |
| Without 2026Q2 | 381 | -0.0145 (-0.0295 to +0.0004) |
| Without 2026Q3 | 380 | -0.0199 (-0.0363 to -0.0034) |
| Without 2026Q4 | 424 | -0.0159 (-0.0311 to -0.0006) |

| Quarter on its own | Tasks | Average effect |
|---|---|---|
| 2024Q2 | 6 | -0.1065 |
| 2024Q3 | 47 | -0.0051 |
| 2024Q4 | 45 | +0.0016 |
| 2025Q1 | 48 | -0.0340 |
| 2025Q2 | 46 | -0.0241 |
| 2025Q3 | 47 | -0.0342 |
| 2025Q4 | 46 | -0.0158 |
| 2026Q1 | 48 | -0.0078 |
| 2026Q2 | 45 | -0.0277 |
| 2026Q3 | 46 | +0.0168 |
| 2026Q4 | 2 | -0.0267 |

### Were the cases missing from the first published result different?

|  | Tasks | EPS rose | Tougher regression's Brier |
|---|---|---|---|
| Included | 399 | 64% | 0.1786 |
| Left out | 27 | 48% | 0.2136 |

| Quarter | Included | Left out | Share left out |
|---|---|---|---|
| 2024Q2 | 6 | 0 | 0% |
| 2024Q3 | 44 | 3 | 6% |
| 2024Q4 | 41 | 4 | 9% |
| 2025Q1 | 46 | 2 | 4% |
| 2025Q2 | 43 | 3 | 6% |
| 2025Q3 | 43 | 4 | 8% |
| 2025Q4 | 42 | 4 | 9% |
| 2026Q1 | 46 | 2 | 4% |
| 2026Q2 | 43 | 2 | 4% |
| 2026Q3 | 43 | 3 | 6% |
| 2026Q4 | 2 | 0 | 0% |

| Firm | Included | Left out |
|---|---|---|
| ABBV | 6 | 3 |
| CVX | 7 | 2 |
| JNJ | 7 | 2 |
| MSFT | 7 | 2 |
| UNH | 7 | 2 |
| AAPL | 8 | 1 |
| ADBE | 8 | 1 |
| CAT | 8 | 1 |
| CMCSA | 8 | 1 |
| COST | 9 | 1 |
| HD | 9 | 1 |
| MRK | 8 | 1 |
| MS | 8 | 1 |
| NEE | 6 | 1 |
| NKE | 8 | 1 |
| ORCL | 9 | 1 |
| PEP | 8 | 1 |
| PFE | 8 | 1 |
| T | 8 | 1 |
| VZ | 8 | 1 |
| WMT | 9 | 1 |
