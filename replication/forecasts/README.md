# Every probability the AI models gave

One row per answer. Written by `uv run era publish`; the settings behind each file are in
[MANIFEST.json](../MANIFEST.json).

| Column | Meaning |
|---|---|
| task_id, ticker, quarter, period_end | which firm and quarter |
| eps_rose | 1 if EPS beat the same quarter last year. Blank in the `ai-*` files: they forecast whether a firm beats analysts, and that outcome comes from licensed data |
| made_at | when the forecast was made (UTC) |
| round | 0 = answered alone, 1 = after a second look or a debate |
| member, model, sample | which member of the team, which model, and which of its repeated answers |
| probability | the forecast. Blank if the answer couldn't be read |
| finish_reason | `length` would mean the answer was cut off |

| Files | Result |
|---|---|
| `teamwork-*` | 4 and 5 |
| `reading-*` | 6 |
| `ai-analysts-2`, `ai-told` | 3 |
