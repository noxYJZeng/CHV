import numpy as np

from chv.w0 import (GENERIC, TEMPLATE_ANSWER, analyze, best_sibling, dtext, leaks, query_of, shuffle_within)


def test_best_sibling_skips_invalid_and_ties_to_first():
    assert best_sibling([[1.0], [0.5], [1.0]], ["invalid", "search", "answer"]) == 2
    assert best_sibling([[0.5], [0.5]], ["search", "answer"]) == 0
    assert best_sibling([[1.0]], ["invalid"]) is None


def test_dtext_templates_and_leak_fallback():
    acts = ["<search>capital of France</search>", "<answer>Paris</answer>"]
    d = dtext(acts, [[0.9], [0.1]], ["Paris"], ["Paris"], "Question: what is the capital of France?")
    assert d["source"] == "template" and '"capital of France"' in d["text"]
    d = dtext(acts, [[0.1], [0.9]], ["Paris"], ["Paris"], "q")
    assert d["text"] == TEMPLATE_ANSWER and "Paris" not in d["text"]
    leak = ["<search>is Paris the capital of France</search>"]
    d = dtext(leak, [[0.9]], ["Paris"], [], "Question: capital of France?")
    assert d["text"] == GENERIC and d["source"] == "leak"
    # an answer string already visible in the retrieved evidence is not a leak
    assert not leaks("Paris population", ["Paris"], "Doc 1: Paris is the capital of France.")
    assert query_of("<search> x y </search>") == "x y"


def test_shuffle_within_source_never_keeps_own_text():
    texts = [f"t{i}" for i in range(6)]
    groups = ["nq"] * 3 + ["hotpotqa"] * 3
    s = shuffle_within(texts, groups, 1)
    assert all(a != b for a, b in zip(texts, s))
    assert set(s[:3]) == set(texts[:3]) and set(s[3:]) == set(texts[3:])


def _rows(gain, n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base = rng.uniform(0.2, 0.6)
        r = {"data_source": "nq" if i % 2 else "hotpotqa", "best_type": "search" if i % 3 else "answer",
             "dtext_source": "template"}
        for m in ("f1", "em"):
            r[f"{m}_none"] = base
            r[f"{m}_generic"] = base
            r[f"{m}_shuffled"] = base - 0.05
            r[f"{m}_dtext"] = base + gain + 0.02 * rng.normal()
            r[f"{m}_dact"] = base + 0.03
        rows.append(r)
    return rows


def test_w0_rule_needs_both_none_and_generic():
    assert analyze(_rows(0.05), n_boot=300)["decision"]["W0_passed"]
    # better than shuffled only (the earlier failure pattern): not passed
    rep = analyze(_rows(-0.01), n_boot=300)
    assert not rep["decision"]["W0_passed"]
    assert rep["f1"]["comparisons"]["dtext-shuffled"]["all"]["diff"] > 0
