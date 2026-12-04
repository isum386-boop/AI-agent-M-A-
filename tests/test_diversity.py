import pytest

from era.config import ModelSpec
import random

from era.diversity import corr, error_correlations, forecast_table, pair_report, shared_error_corr

Y = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
# error sizes per task; p = 1 - m when outcome is 1, else m
M = {
    "a": [.10, .40, .20, .30, .50, .10, .30, .20, .40, .15],
    "b": [.12, .38, .22, .31, .48, .12, .29, .21, .41, .14],   # ~same mistakes as a
    "c": [.50, .10, .30, .20, .10, .40, .20, .50, .15, .35],   # different mistakes
    "d": [.48, .12, .31, .19, .12, .41, .19, .49, .16, .33],   # ~same mistakes as c
}


def _spec(key, origin, weights):
    return ModelSpec(key, "fake-" + key, None, 0, 0, origin, weights)


def _p(m, y):
    return 1 - m if y else m


def _rows(models=("a", "b", "c", "d"), shift=0.0):
    rows = []
    for t, y in enumerate(Y):
        members = [{"model_key": k, "sample_idx": 0, "parse_ok": True,
                    "probability": _p(M[k][t], y)} for k in models]
        rows.append({"task_id": f"t{t}", "label": y, "members": members})
    return rows


def test_corr():
    assert corr([1, 2, 3], [2, 4, 6]) == pytest.approx(1)
    assert corr([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
    assert corr([1, 1, 1], [1, 2, 3]) is None


def test_same_model_samples_get_distinct_labels():
    row = {"task_id": "t", "label": 1, "members": [
        {"model_key": "claude", "sample_idx": i, "parse_ok": True, "probability": .6} for i in range(3)]}
    probs, _ = forecast_table([row])
    assert sorted(probs) == ["claude#0", "claude#1", "claude#2"]


def test_pair_error_correlations_rank_correctly():
    models = {k: _spec(k, "US" if k in "ab" else "CN", "closed" if k in "ab" else "open") for k in M}
    rep = error_correlations(_rows(), models)
    pairs = rep["pairs"]
    assert pairs["a|b"]["shared_error_corr"] > 0.95
    assert pairs["a|c"]["shared_error_corr"] < pairs["a|b"]["shared_error_corr"]
    assert pairs["a|b"]["n"] == 10 and len(pairs["a|b"]["shared_error_corr_ci95"]) == 2
    g = rep["groups"]["origin"]
    assert g["within_pairs"] == ["a|b", "c|d"]
    assert g["within_minus_cross_shared_error_corr"] > 0  # same-origin models share more mistakes


def test_collinearity_warning_only_when_groups_coincide():
    tied = {k: _spec(k, "US" if k in "ab" else "CN", "closed" if k in "ab" else "open") for k in M}
    assert "warning" in error_correlations(_rows(), tied)
    broken = dict(tied, b=_spec("b", "US", "open"))  # a US open-weight model breaks the tie
    assert "warning" not in error_correlations(_rows(), broken)


def _debate_rows(k1, k2, final_shift, drop=None):
    rows = []
    for t, y in enumerate(Y):
        if t == drop:
            continue
        p0 = (_p(M[k1][t], y) + _p(M[k2][t], y)) / 2
        pf = min(max(p0 + (final_shift if y else -final_shift), 0.01), 0.99)
        mem = lambda p: [{"model_key": k, "sample_idx": 0, "parse_ok": True, "probability": p}
                         for k in (k1, k2)]
        rows.append({"task_id": f"t{t}", "label": y, "rounds": [
            {"p": p0, "dispersion": 0, "members": [
                {"model_key": k, "sample_idx": 0, "parse_ok": True, "probability": _p(M[k][t], y)}
                for k in (k1, k2)]},
            {"p": pf, "dispersion": 0, "members": mem(pf)}]})
    return rows


def test_pair_report():
    models = {k: _spec(k, "US" if k in "ab" else "CN", "closed" if k in "ab" else "open") for k in M}
    rep = pair_report({("a", "b"): _debate_rows("a", "b", 0.0),          # same group: no gain
                       ("a", "c"): _debate_rows("a", "c", 0.1, drop=3)},  # cross group: gains
                      models)
    assert rep["n_common_tasks"] == 9  # restricted to tasks both pairs completed
    by = {p["pair"]: p for p in rep["pairs"]}
    assert by["a+b"]["same_origin"] and not by["a+c"]["same_origin"]
    assert by["a+b"]["effect_of_working_together"]["mean"] == 0
    assert by["a+c"]["effect_of_working_together"]["mean"] < 0
    assert rep["pairs"][0]["pair"] == "a+c"  # sorted: least shared blind spots first
    assert rep["by_group"]["origin"]["different_minus_same_effect"]["mean"] < 0


def test_independent_random_models_share_no_blind_spots():
    """The bug this metric fixes: raw error correlation is high even for independent guessers."""
    rng = random.Random(1)
    ys = [int(rng.random() < 0.8) for _ in range(500)]
    pa = [rng.uniform(0.3, 0.7) for _ in ys]
    pb = [rng.uniform(0.3, 0.7) for _ in ys]
    raw = corr([p - y for p, y in zip(pa, ys)], [p - y for p, y in zip(pb, ys)])
    assert raw > 0.8                                     # misleading
    assert abs(shared_error_corr(pa, pb, ys)) < 0.1      # correct: no shared blind spots


def _lineup():
    from era.config import ModelSpec as S
    return {
        "claude": S("claude", "fake-1", None, 0, 0, "US", "closed", "Anthropic"),
        "gpt_oss": S("gpt_oss", "fake-2", None, 0, 0, "US", "open", "OpenAI"),
        "qwen_max": S("qwen_max", "fake-3", None, 0, 0, "CN", "closed", "Alibaba"),
        "deepseek": S("deepseek", "fake-4", None, 0, 0, "CN", "open", "DeepSeek"),
        "gpt": S("gpt", "fake-5", None, 0, 0, "US", "closed", "OpenAI"),
        "qwen": S("qwen", "fake-6", None, 0, 0, "CN", "open", "Alibaba"),
    }


def test_balanced_lineup_has_no_problems():
    from era.diversity import design_summary
    d = design_summary(["claude", "gpt_oss", "qwen_max", "deepseek"], _lineup())
    assert d["balanced"] and d["problems"] == []
    assert d["grid"]["US"] == {"closed": ["claude"], "open": ["gpt_oss"]}
    kinds = list(d["pairs"].values())
    assert sum(k.startswith("same origin;") for k in kinds) == 2
    assert sum(k.startswith("same weights;") for k in kinds) == 2
    assert sum(k.startswith("nothing shared") for k in kinds) == 2


def test_old_lineup_is_flagged():
    from era.diversity import design_summary
    d = design_summary(["claude", "gpt", "deepseek", "qwen"], _lineup())
    assert not d["balanced"]
    assert any("unbalanced" in p for p in d["problems"])
    assert any("origin and weights" in p for p in d["problems"])


def test_same_lab_pairs_confound_lab_with_origin():
    from era.diversity import collinearity_warning
    # open vs closed within each lab: country and lab now move together
    warn = collinearity_warning(["gpt", "gpt_oss", "qwen_max", "qwen"], _lineup())
    assert warn and "origin and lab" in warn
