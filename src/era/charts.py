"""The two README charts, written as plain SVG so they need no plotting library."""
from __future__ import annotations

from html import escape

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, GREY = "#257de0", "#a3a3a3"
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""
W = 760
TIE = 0.002  # Brier difference too small to call either way in one year

LABELS = {
    "eps_momentum": "Earnings rose last quarter",
    "eps_trend": "Earnings rose in the quarters before that",
    "sales_growth": "Sales growing",
    "margin_change": "Profit margin widening",
    "tough_comparison": "Unusually good quarter a year ago",
    "breadth": "More firms reporting higher earnings",
    "market_sales_growth": "Sales growing across all firms",
    "head_start": "Already earning more than the target",
    "beat_record": "Beat analysts in recent quarters",
    "last_surprise": "Big positive surprise last time",
    "revision": "Estimates raised over three months",
    "upgrade_balance": "More analysts raising than lowering",
    "disagreement": "Analysts disagree",
    "beat_breadth": "More firms beating analysts",
}
RIVALS = {"persistence": "simple rule: a rise follows a rise",
          "firm_base_rate": "simple rule: the firm's own record"}


def _text(x, y, s, size=13, fill=INK, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def _line(x1, y1, x2, y2, stroke=GRID, width=1.0, extra="") -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{width}" {extra}/>')


def _dot(x, y, fill) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{fill}" stroke="{SURFACE}" stroke-width="2"/>'


def _svg(height: int, title: str, description: str, body: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
            f'role="img" aria-label="{escape(description, quote=True)}" {FONT}>\n<title>{escape(title)}</title>\n'
            f'<rect width="{W}" height="{height}" rx="8" fill="{SURFACE}"/>\n' + "\n".join(body) + "\n</svg>\n")


def effects_chart(effects: list[dict], outcome: str = "a rise in earnings per share") -> str:
    rows = sorted(effects, key=lambda e: -e["points"])
    left, right, top, step = 300, W - 70, 100, 36
    limit = max(abs(v) for e in rows for v in e["ci95"])
    limit = 5 * (int(limit // 5) + 1)
    bottom = top + step * len(rows)

    def x(v):
        return left + (v + limit) / (2 * limit) * (right - left)
    title = f"What predicts {outcome}"
    body = [_text(24, 34, title, 18, weight=600),
            _text(24, 56, "Change in its chance, in percentage points, when each is one standard deviation "
                          "higher", 13, MUTED),
            _dot(30, 76, BLUE), _text(42, 80, "clear effect", 12, MUTED),
            _dot(130, 76, GREY), _text(142, 80, "can't be told apart from zero", 12, MUTED)]
    for v in range(-limit, limit + 1, 5):
        body += [_line(x(v), top, x(v), bottom, GREY if v == 0 else GRID),
                 _text(x(v), bottom + 18, f"{v:+d}" if v else "0", 12, MUTED, "middle")]
    for i, e in enumerate(rows):
        y = top + step * (i + 0.5)
        lo, hi = e["ci95"]
        colour = BLUE if lo > 0 or hi < 0 else GREY
        body += [_text(left - 14, y + 4, LABELS[e["feature"]], 13, anchor="end"),
                 _line(x(lo), y, x(hi), y, colour, 2, 'stroke-linecap="round"'), _dot(x(e["points"]), y, colour),
                 _text(right + 58, y + 4, f"{e['points']:+.1f}", 13, anchor="end")]
    body.append(_text(24, bottom + 44, "Lines are 95% intervals, clustered by firm and quarter.", 12, MUTED))
    return _svg(bottom + 60, title, title + ": " + "; ".join(
        f"{LABELS[e['feature']]} {e['points']:+.1f} points" for e in rows), body)


def by_year_chart(years: list[dict], rival: str = "persistence") -> str:
    left, right, top, step = 90, W - 40, 100, 30
    values = [y[k] for y in years for k in ("regression", "rival")] + [0.25]
    lo, hi = int(min(values) * 50) / 50, (int(max(values) * 50) + 1) / 50
    bottom = top + step * len(years)

    def x(v):
        return left + (v - lo) / (hi - lo) * (right - left)
    gaps = [y["rival"] - y["regression"] for y in years]
    wins, ties = sum(g > TIE for g in gaps), sum(abs(g) <= TIE for g in gaps)
    title = (f"The regression beat the simple rule in {wins} of {len(years)} years"
             + (f" and tied in {ties}" if ties else ""))
    body = [_text(24, 34, title, 18, weight=600),
            _text(24, 56, "Brier score on quarters it hadn't seen. Further left is better.", 13, MUTED),
            _dot(30, 76, BLUE), _text(42, 80, "regression", 12, MUTED),
            _dot(126, 76, GREY), _text(138, 80, RIVALS[rival], 12, MUTED)]
    for i in range(round((hi - lo) / 0.02) + 1):
        v = lo + 0.02 * i
        body += [_line(x(v), top, x(v), bottom), _text(x(v), bottom + 18, f"{v:.2f}", 12, MUTED, "middle")]
    body += [_line(x(0.25), top, x(0.25), bottom, MUTED, 1.5, 'stroke-dasharray="6 4"'),
             _text(x(0.25), top - 8, "coin flip 0.25", 12, MUTED, "middle")]
    for i, r in enumerate(years):
        y = top + step * (i + 0.5)
        body += [_text(left - 24, y + 4, str(r["year"]), 13, anchor="end"),
                 _line(x(r["regression"]), y, x(r['rival']), y, GREY, 2),
                 _dot(x(r['rival']), y, GREY), _dot(x(r["regression"]), y, BLUE)]
    return _svg(bottom + 34, title, title + ". " + "; ".join(
        f"{r['year']}: regression {r['regression']:.3f}, simple rule {r['rival']:.3f}" for r in years), body)


def debate_chart(s: dict) -> str:
    """Debate minus second look: overall, without the pilot, and leaving out each quarter."""
    rows = [("All tasks", s["all"], BLUE), ("Without the pilot", s["without_pilot"], BLUE)] if "without_pilot" in s \
        else [("All tasks", s["all"], BLUE)]
    rows += [(f"Without {x['quarter']}", x, GREY) for x in s["leaving_out"]]
    left, right, top, step = 170, W - 90, 84, 32
    limit = 0.01 * (int(max(abs(v) for _, e, _ in rows for v in e["ci95"]) / 0.01) + 1)
    bottom = top + step * len(rows)

    def x(v):
        return left + (v + limit) / (2 * limit) * (right - left)
    title = "Debate made no clear difference, whichever quarter is left out" if all(
        e["ci95"][0] <= 0 <= e["ci95"][1] for _, e, _ in rows) else "How the debate effect changes with the tasks used"
    body = [_text(24, 34, title, 18, weight=600),
            _text(24, 56, "Debate minus second look, change in Brier score. Left of zero means debate helped.", 13, MUTED)]
    ticks = round(limit / 0.01)
    for i in range(-ticks, ticks + 1, 2 if ticks > 4 else 1):
        v = i * 0.01
        body += [_line(x(v), top, x(v), bottom, GREY if i == 0 else GRID),
                 _text(x(v), bottom + 18, f"{v:+.2f}" if i else "0", 12, MUTED, "middle")]
    for i, (name, e, colour) in enumerate(rows):
        y = top + step * (i + 0.5)
        body += [_text(left - 14, y + 4, name, 13, anchor="end", weight=600 if colour == BLUE else 400),
                 _line(x(e["ci95"][0]), y, x(e["ci95"][1]), y, colour, 2, 'stroke-linecap="round"'),
                 _dot(x(e["mean"]), y, colour), _text(right + 78, y + 4, f"{e['mean']:+.4f}", 13, anchor="end")]
    body.append(_text(24, bottom + 44, "Lines are 95% intervals, clustered by firm and quarter.", 12, MUTED))
    return _svg(bottom + 60, title, title + ": " + "; ".join(f"{n} {e['mean']:+.4f}" for n, e, _ in rows), body)
