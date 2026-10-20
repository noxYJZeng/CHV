import numpy as np

from chv.cf_1b_analysis import analyze, compare, decision
from chv.scripts.cf_1b import calibrate_lambda


def test_calibrate_lambda_rule():
    deltas = [0.1, -0.1, 0.2, -0.2, 3.0]  # |clip| = .1 .1 .2 .2 1 -> median 0.2
    adv = [1.0, -1.0, 0.5, -0.5, 0.0, 0.0]
    scores = [1, 0, 1, 0, 1, 1]
    groups = ["a", "a", "b", "b", "c", "c"]  # group c has equal scores: excluded
    r = calibrate_lambda(deltas, adv, scores, groups)
    assert np.isclose(r["median_abs_adv"], 0.75) and np.isclose(r["median_abs_clip_delta"], 0.2)
    assert np.isclose(r["lambda"], 0.25 * 0.75 / 0.2) and r["n_adv"] == 4 and np.isclose(r["share_delta_clipped"], 0.2)


def _ev(match_answer, match_search, f1=0.3):
    held = [{"qid": f"a{i}", "data_source": "nq", "decisive": True, "label": "answer", "match": match_answer,
             "search_share": 1 - match_answer, "f1": f1, "em": f1} for i in range(10)]
    held += [{"qid": f"s{i}", "data_source": "hotpotqa", "decisive": True, "label": "search", "match": match_search,
              "search_share": match_search, "f1": f1, "em": f1} for i in range(30)]
    held += [{"qid": f"t{i}", "data_source": "nq", "decisive": False, "label": None, "match": None,
              "search_share": 0.9, "f1": f1, "em": f1} for i in range(20)]
    dev = [{"qid": f"d{s}{i}", "data_source": s, "em": f1, "f1": f1, "turns": 2} for s in ("nq", "hotpotqa")
           for i in range(5)]
    return {"heldout": held, "dev": dev}


def test_compare_and_decision():
    cond = [_ev(0.5, 0.95), _ev(0.4, 0.95), _ev(0.6, 0.95)]
    fixed = [_ev(0.1, 0.95)] * 3
    c = compare(cond, fixed, "match", "answer", n_boot=200)
    assert np.isclose(c["diff"], 0.4) and c["n_states"] == 10 and all(x > 0 for x in c["per_seed"])
    d = compare(cond, fixed, "match", "decisive", n_boot=200)
    assert np.isclose(d["diff"], 0.4 * 10 / 40)
    assert decision(c, d)["expand_to_writer_trial"]
    # one seed reversed -> not all seeds positive
    c2 = compare([_ev(0.5, 0.95), _ev(0.05, 0.95), _ev(0.6, 0.95)], fixed, "match", "answer", n_boot=200)
    assert not decision(c2, d)["expand_to_writer_trial"]
    # gains on answer states bought by losing search states -> guard fails
    trade = [_ev(0.5, 0.5)] * 3
    assert not decision(compare(trade, fixed, "match", "answer", n_boot=200),
                        compare(trade, fixed, "match", "decisive", n_boot=200))["expand_to_writer_trial"]


def test_analyze_full_report_with_pi0():
    evals = {a: [_ev(0.2, 0.9)] * 3 for a in ("grpo", "fixed", "cond", "gated")}
    evals["pi0"] = [_ev(0.1, 0.9)]
    rep = analyze(evals, n_boot=100)
    assert set(rep["decision"]) >= {"expand_to_writer_trial"} and not rep["decision"]["expand_to_writer_trial"]
    assert "cond-pi0" in rep["heldout"] and rep["heldout"]["cond-pi0"]["match|answer"]["per_seed"] == []
    assert np.isclose(rep["dev"]["cond-fixed"]["em"]["diff"], 0.0)
    assert np.isclose(rep["levels"]["pi0"]["match|answer"], 0.1)
