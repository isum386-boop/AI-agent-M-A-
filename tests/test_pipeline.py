import json
from datetime import date

import pytest

from era.agents import parse_answer, parse_probability
from era.config import load_models
from era.experiment import make_setup, run
from era.llm import BudgetExceeded, LLMClient, key_problem, patiently
from era.scoring import baselines, brier, exposure, score
from era.sec import _exhibit, extract_mda, html_to_text
from era.store import PointInTimeStore
from era.tasks import build_tasks, eps_known_as_of, quarterly_eps

QUIET = dict(log=lambda *_: None)


@pytest.fixture
def lab(tmp_path, facts, docs_dir):
    hist = {"FAKE": quarterly_eps(facts, "FAKE")}
    tasks = build_tasks(hist["FAKE"], date(2023, 1, 1), date(2023, 12, 31))
    llm = LLMClient(load_models(), 1.0, tmp_path / "calls.jsonl", cache_dir=tmp_path / "cache")

    def go(name, kind="B", **kw):
        out = tmp_path / name / "predictions.jsonl"
        n = run(tasks, make_setup(kind, ["fake"], 3), llm, PointInTimeStore(docs_dir), hist, out,
                kind, **{**QUIET, **kw})
        return n, [json.loads(l) for l in out.read_text().splitlines()]
    go.tasks, go.llm, go.tmp = tasks, llm, tmp_path
    return go


def test_eps_history_is_point_in_time(facts):
    known = eps_known_as_of(quarterly_eps(facts, "FAKE"), date(2023, 3, 31))
    assert max(o.period_end for o in known) == date(2022, 9, 30)


def test_store_only_returns_past_documents(docs_dir):
    docs = PointInTimeStore(docs_dir).documents("FAKE", date(2023, 3, 31))
    assert [d.doc_id for d in docs] == ["a2", "a1"]  # newest first; a3, a4 hidden


def test_parse_probability_variants():
    assert parse_probability('{"probability_up": 0.62, "rationale": "x"}') == (0.62, "x")
    assert parse_probability('Sure! ```json\n{"probability_up": 1.0}\n```')[0] == 0.99
    assert parse_probability("probability_up: 0.3")[0] == 0.3
    assert parse_probability('{"probability_up": 62}')[0] == 0.62    # percent, not certainty
    assert parse_probability('{"probability_up": 0.2} wait, {"probability_up": 0.7}')[0] == 0.7
    assert parse_probability("Margins {rose}. {\"probability_up\": 0.4}")[0] == 0.4
    assert parse_probability("no idea")[0] is None
    assert parse_probability('{"probability_up": -3}')[0] is None
    assert parse_answer('{"recalled_eps": 1.52, "probability_up": 0.9}')["recalled_eps"] == 1.52


def test_setups():
    assert make_setup("A", ["claude"]) == [("claude", 0)]
    assert make_setup("B", ["claude"], 3) == [("claude", 0), ("claude", 1), ("claude", 2)]
    assert make_setup("C", ["claude", "gpt", "deepseek"]) == [("claude", 0), ("gpt", 0), ("deepseek", 0)]
    with pytest.raises(ValueError):
        make_setup("C", ["claude"])


def test_end_to_end_with_fake_models(lab):
    n, rows = lab("r")
    assert n == 3 and all(0 < r["p"] < 1 and len(r["members"]) == 3 for r in rows)
    assert lab("r")[0] == 0  # resumes, no duplicate work
    rep = score(rows, lab.tasks, load_models())
    assert rep["setup"]["n"] == 3 and "skill" in rep["baselines"]["firm_base_rate"]
    calls = [json.loads(l) for l in (lab.tmp / "calls.jsonl").read_text().splitlines()]
    q1_calls = [c for c in calls if "Today's date is 2023-03-31" in c["messages"][0]["content"]]
    assert q1_calls
    for c in q1_calls:
        ctx = c["messages"][-1]["content"]
        assert "text of a2" in ctx                                  # past: visible
        assert "text of a3" not in ctx and "text of a4" not in ctx  # same day / future: hidden


def test_reusing_a_name_with_other_settings_is_refused(lab):
    lab("r")
    with pytest.raises(ValueError, match="different settings"):
        lab("r", protocol="debate", rounds=1)


def test_recall_probe_sends_no_documents_and_spots_memorised_figures(lab):
    lab.llm.fake_responder = lambda m, i, k: '{"recalled_eps": 1.30, "probability_up": 0.9}'
    _, rows = lab("mem", kind="A", recall=True)
    calls = [json.loads(l) for l in (lab.tmp / "calls.jsonl").read_text().splitlines()]
    assert not any("text of" in m["content"] or "EPS history" in m["content"]
                   for c in calls for m in c["messages"])
    probe = score(rows, lab.tasks, load_models())["recall_probe"]["fake"]
    assert probe["contaminated_tasks"] == ["FAKE-2023-03-31"]  # the quarter that really was 1.30


def test_api_failures_are_skipped_then_stop_the_run(lab):
    def down(*_):
        raise ConnectionError("down")
    lab.llm.fake_responder = down
    log = []
    out = lab.tmp / "f"
    with pytest.raises(FileNotFoundError):  # nothing was written
        lab("f", kind="A", log=log.append)
    assert sum("skipped" in l for l in log) == 3 and "Stopping" in log[-1] and (out / "run.json").exists()


def test_a_refused_key_stops_the_run_at_once(lab):
    class AuthenticationError(Exception):
        pass

    def refuse(*_):
        raise AuthenticationError("bad key")
    lab.llm.fake_responder, log = refuse, []
    with pytest.raises(FileNotFoundError):
        lab("k", kind="A", log=log.append)
    assert len(log) == 1 and "key was refused" in log[0]


def test_waits_when_hosts_are_busy_but_not_for_other_errors():
    class RateLimitError(Exception):
        pass
    waited, answers = [], iter([RateLimitError(), RateLimitError(), "ok"])

    def call():
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    assert patiently(call, sleep=waited.append) == "ok" and waited == [15, 30]
    with pytest.raises(KeyError):
        patiently(lambda: {}["x"], sleep=waited.append)
    assert len(waited) == 2


def test_key_problems_are_explained_without_showing_the_key(tmp_path, monkeypatch):
    spec, env = [load_models()["gpt_oss"]], tmp_path / ".env"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert "no .env file" in key_problem(spec, env)
    (tmp_path / ".env.txt").write_text("")
    assert ".env.txt" in key_problem(spec, env)
    env.write_text("OPENROUTER_API_KEY=\n")
    assert "nothing after" in key_problem(spec, env)
    monkeypatch.setenv("OPENROUTER_API_KEY", '"secret123"')
    assert "doesn't look right" in key_problem(spec, env) and "secret123" not in key_problem(spec, env)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-x")
    assert key_problem(spec, env) is None
    assert key_problem([load_models()["fake"]], env) is None


def test_cut_off_answers_are_not_cached(tmp_path):
    llm = LLMClient(load_models(), 1.0, tmp_path / "c.jsonl", cache_dir=tmp_path / "cache",
                    fake_responder=lambda *_: "")
    llm.complete("fake", [{"role": "user", "content": "hi"}])
    assert not list((tmp_path / "cache").iterdir())


def test_budget_guard(tmp_path):
    llm = LLMClient(load_models(), 0.0, tmp_path / "c.jsonl", cache_dir=tmp_path / "cache")
    with pytest.raises(BudgetExceeded):
        llm.complete("fake", [{"role": "user", "content": "hi"}])


def test_unpriced_real_model_refused(tmp_path):
    llm = LLMClient(load_models(), 5.0, tmp_path / "c.jsonl", cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="prices"):
        llm.complete("gpt", [{"role": "user", "content": "hi"}])


def test_main_lineup_settings():
    m = load_models()
    assert "temperature" not in m["claude"].params  # Claude rejects it with an error
    for k in ("claude", "gpt_oss", "qwen_max", "deepseek"):
        assert m[k].priced and m[k].clean_after and "FILL-ME" not in m[k].litellm_id
    for k in ("gpt_oss", "deepseek"):  # open weights: named US hosts only
        hosts = {h.split("/")[0] for h in m[k].params["extra_body"]["provider"]["only"]}
        assert hosts and hosts <= {"deepinfra", "crusoe", "coreweave"}


def test_openai_pair_differs_only_in_size():
    m = load_models()
    a, b = m["gpt41"], m["gpt41_mini"]
    assert (a.training_cutoff, a.released, a.lab, a.params) == (b.training_cutoff, b.released, b.lab, b.params)
    assert a.input_per_mtok > b.input_per_mtok > 0
    assert a.clean_after == m["gpt_oss"].clean_after  # the same unseen quarters


def test_exposure():
    m = load_models()
    row = {"period_end": "2026-06-30", "reported_on": "2026-08-01"}
    assert exposure(row, m["gpt_oss"]) == "unseen"       # cutoff June 2024
    assert exposure(row, m["claude"]) == "unclear"       # ends on the cutoff, reported after
    assert exposure(row, m["deepseek"]) == "unseen"      # no cutoff: judged by release date
    assert exposure({"period_end": "2025-12-31", "reported_on": "2026-02-01"}, m["claude"]) == "seen"
    assert exposure({"period_end": "2025-12-31", "reported_on": "2026-02-01"}, m["deepseek"]) == "unclear"


def test_baselines_use_only_reported_outcomes(facts):
    tasks = build_tasks(quarterly_eps(facts, "FAKE"), date(2023, 1, 1), date(2023, 12, 31))
    b = baselines(tasks)
    assert b["firm_base_rate"][tasks[0].task_id] == 0.5           # nothing reported yet
    assert b["firm_base_rate"][tasks[1].task_id] == pytest.approx(2 / 3)  # one rise on file
    assert b["persistence"][tasks[2].task_id] == pytest.approx(1 / 2)     # last was a fall, no history
    assert brier([1.0, 0.0], [1, 0]) == 0.0


# ---------------------------------------------------------------- reading filings

def test_mda_extraction_skips_contents_page_and_mid_sentence_mentions():
    end = "<p>ITEM 3. QU<span>ANTITATIVE</span> AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK</p>"
    html = ("<p>See Management’s Discussion and Analysis for details.</p>"
            "<p>Item 2. Management's Discussion and Analysis ... 12</p>"
            "<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk ... 20</p>"
            "<ix:header>junk</ix:header>"
            "<p>ITEM 2. MANAGEMENT’S DISCUSSION AND ANALYSIS</p>"
            "<p>Risks are described in “Quantitative and Qualitative Disclosures About Market Risk”.</p>"
            "<p>" + "Revenue grew. " * 300 + "</p><p>The end.</p>" + end + "<p>Item 4. Controls</p>")
    mda = extract_mda(html_to_text(html))
    assert mda.startswith("ITEM 2. MANAGEMENT’S") and mda.endswith("The end.") and "junk" not in mda


def test_mda_cross_reference_falls_back_to_the_overview():
    text = ("Item 2.\nManagement’s Discussion and Analysis\nPage 5\nItem 3.\nQuantitative and Qualitative "
            "Disclosures\n" + "Cover page. " * 100 + "\nOverview\n" + "Loans grew. " * 400)
    assert extract_mda(text).startswith("Overview\nLoans grew")


def test_table_rows_stay_on_one_line():
    html = ("<table><tr><td><div>Diluted <span>EPS</span></div></td><td><p>$</p></td><td><p>2.70</p></td>"
            "<td>1.30</td></tr><tr><td>Revenue</td><td></td><td>57.0</td><td>35.1</td></tr></table>")
    assert html_to_text(html).splitlines() == ["Diluted EPS $2.70 1.30", "Revenue 57.0 35.1"]


def test_press_release_is_found_by_type_not_file_name():
    page = ("<table class='tableFile'><tr><th>Seq</th></tr>"
            "<tr><td>1</td><td>8-K</td><td><a>nvda.htm</a> iXBRL</td><td>8-K</td></tr>"
            "<tr><td>2</td><td>x</td><td><a>chart.jpg</a></td><td>EX-99.1</td></tr>"
            "<tr><td>3</td><td>x</td><td><a>q3fy27pr.htm</a></td><td>EX-99.1</td></tr></table>")

    class Client:
        def get(self, url):
            return type("R", (), {"text": page})
    assert _exhibit(Client(), 1, "0-0-0", "EX-99") == "q3fy27pr.htm"
    assert _exhibit(Client(), 1, "0-0-0", "EX-13") is None
