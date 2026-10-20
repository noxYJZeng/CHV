import json
import random

import numpy as np

from chv.scripts.cf_1a import run_policy
from chv.search_episode import Episode, Question, new_episode, run_episodes
from chv.type_value import (GUIDANCE, action_type, assign_guidance, cell_report, cluster_bootstrap, contrast_sufficient,
                            forced_partial, label_shares, measure_guidance, measure_types, primary_decision, full_report, state_stats,
                            type_forced_responses)
from tests_chv.conftest import FakePolicy


class FakeTypePolicy(FakePolicy):
    """FakePolicy plus partial generation; follows answer-free guidance when ``obey`` is set."""

    def __init__(self, p_correct=0.5, obey=False):
        super().__init__(p_correct)
        self.obey = obey
        self.partial_calls = 0

    def generate(self, prompts, n=1, temperature=1.0, seed=None, **kw):
        outs = super().generate(prompts, n, temperature, seed)
        if self.obey:
            for i, p in enumerate(prompts):
                if GUIDANCE["search"] in p:
                    outs[i] = ["<think>guided</think><search>more</search>"] * n
                elif GUIDANCE["answer"] in p:
                    outs[i] = ["<think>guided</think><answer>Paris</answer>"] * n
        return outs

    def generate_partial(self, prompts, partials, stops, temperature=1.0, seed=None):
        self.partial_calls += 1
        rng = random.Random(seed)
        return ["second hop</search>" if s == "</search>" else
                ("Paris" if rng.random() < self.p else "Lyon") + "</answer>" for s in stops]


def _l1_state(question, env_factory):
    ep = run_episodes([new_episode(question)], FakePolicy(), env_factory, seed=0)[0]
    return Episode(q=ep.q, turns=ep.turns[:1])


def test_action_type_and_forced_partial():
    assert action_type("<think>x</think><search>q</search>") == "search"
    assert action_type("<think>x</think><answer>a</answer>") == "answer"
    assert action_type("no tags") == "invalid"
    assert forced_partial("<think>x</think><answer>a</answer>", "answer") is None
    assert forced_partial("<think>x</think><answer>a</answer>", "search") == "<think>x</think><search>"
    assert forced_partial("no think <answer>a</answer>", "search") == "<search>"


def test_type_forced_keeps_reasoning_and_resamples(question, env_factory):
    s = _l1_state(question, env_factory)
    from chv.search_episode import build_prompt
    p = build_prompt(s.q.question, s.turns)
    pol = FakeTypePolicy()
    out = type_forced_responses(pol, [p, p], ["search", "answer"], 1.0, seed=3)
    assert out[0]["forced"] and out[0]["response"].startswith("<think>done</think><search>")
    assert out[0]["natural_type"] == "answer" and out[0]["type_ok"]
    assert not out[1]["forced"] and out[1]["type_ok"]


def test_measure_types_returns_per_type(question, env_factory):
    s = _l1_state(question, env_factory)
    m = measure_types([s], FakeTypePolicy(p_correct=1.0), env_factory, reps=3, temperature=1.0, seed=5)[0]
    assert set(m) == {"search", "answer"} and all(len(v) == 3 for v in m.values())
    assert all(x["type_ok"] and x["em"] == 1.0 for x in m["answer"])
    assert all(x["forced"] and x["steps"] == 2 for x in m["search"])  # forced search, then the policy answers


def test_guidance_reaches_the_next_action_only(question, env_factory):
    s = _l1_state(question, env_factory)
    res = measure_guidance([s, s], ["search", None], FakeTypePolicy(obey=True), env_factory, n=2, temperature=1.0,
                           seed=1)
    assert [x["type"] for x in res[0]] == ["search", "search"] and all(x["steps"] == 2 for x in res[0])
    assert all(x["type"] == "answer" for x in res[1])


def _rec(qid, layer, src, vs, va, policy="pi0", n=6):
    smp = lambda v: [{"f1": v, "em": v, "type_ok": True, "forced": False}] * n
    return {"qid": qid, "layer": layer, "data_source": src, "policy": policy,
            "A": {"search": smp(vs), "answer": smp(va)}, "B": {"search": smp(vs), "answer": smp(va)}}


def test_assign_guidance_threshold_and_shuffle_within_cell():
    recs = [_rec(f"q{i}", 1, "nq", 1.0 if i % 3 == 0 else 0.0, 0.0 if i % 3 == 0 else 1.0) for i in range(9)]
    recs.append(_rec("tie", 1, "nq", 0.5, 0.4))
    assign_guidance(recs, seed=1)
    tie = recs[-1]
    assert not tie["decisive"] and tie["correct"] is None and tie["shuffled"] is None
    dec = [r for r in recs if r["decisive"]]
    assert sorted(r["correct"] for r in dec) == sorted(r["shuffled"] for r in dec)  # same texts, permuted
    assert [r["correct"] for r in dec] == ["search" if int(r["qid"][1:]) % 3 == 0 else "answer" for r in dec]
    again = [dict(r) for r in recs]
    assign_guidance(again, seed=1)
    assert [r["shuffled"] for r in again] == [r["shuffled"] for r in recs]


def test_state_stats_selection_and_guidance_gain():
    r = _rec("q", 1, "nq", 0.9, 0.1)
    assign_guidance([r])
    r["C"] = {"none": [{"f1": 0.2, "type": "answer"}] * 4, "correct": [{"f1": 0.8, "type": "search"}] * 4,
              "shuffled": [{"f1": 0.3, "type": "answer"}] * 4}
    s = state_stats(r)
    assert np.isclose(s["selection_gain"], 0.9 - 0.2) and np.isclose(s["guidance_gain"], 0.5)
    assert s["match_correct"] == 1.0 and s["match_none"] == 0.0 and not s["shuffled_differs"]


def test_cluster_bootstrap_resamples_questions():
    stats = [{"qid": "a", "decisive": True, "x": 1.0}, {"qid": "a", "decisive": True, "x": 1.0},
             {"qid": "b", "decisive": False, "x": 0.0}]
    allr = cluster_bootstrap(stats, "x", False, n_boot=200)
    assert np.isclose(allr["mean"], 2 / 3) and allr["n_questions"] == 2
    dec = cluster_bootstrap(stats, "x", True, n_boot=200)
    assert dec["mean"] == 1.0 and dec["ci95"] == [1.0, 1.0]


def test_pipeline_end_to_end_and_resume(tmp_path, env_factory):
    qs = [Question(qid=f"{s}-{i}", question="What is the capital of France?", ground_truth={"target": ["Paris"]},
                   data_source=s) for s in ("nq", "hotpotqa") for i in range(3)]
    pol = FakeTypePolicy(obey=True)
    recs = run_policy("pi0", pol, env_factory, qs, tmp_path, seed=7)
    assert len(recs) == 12 and {r["layer"] for r in recs} == {0, 1}
    assert all(len(r["A"]["search"]) == 6 and len(r["B"]["answer"]) == 6 and len(r["C"]["none"]) == 8 for r in recs)
    assert all(set(r["C"]) == ({"none", "correct", "shuffled"} if r["decisive"] else {"none"}) for r in recs)
    calls = pol.calls
    again = run_policy("pi0", pol, env_factory, qs, tmp_path, seed=7)
    assert pol.calls == calls and [r["state_id"] for r in again] == [r["state_id"] for r in recs]
    rep = full_report(recs, n_boot=100)
    assert "pi0|Lall|all" in rep["f1"] and "pi0|L1|hotpotqa" in rep["em"]
    d = primary_decision(rep)
    assert d["cell"] == "pi0|L1|all" and set(d) >= {"selection_gain_positive", "guidance_gain_positive",
                                                     "contrast_sufficient", "correct_minus_none", "proceed_to_1b"}
    assert not d["contrast_sufficient"] and d["guidance_gain_positive"] is None and not d["proceed_to_1b"]
    json.dumps(rep)


def _st(qid, D, differs=True, gain=0.5, sel=0.3):
    dec = abs(D) >= 0.2
    s = {"qid": qid, "decisive": dec, "D_A": D, "selection_gain": sel if dec else 0.0}
    if dec:
        s.update(shuffled_differs=differs, guidance_gain=gain, correct_minus_none=gain,
                 guidance_gain_differs=gain if differs else float("nan"))
    return s


def test_label_shares_and_contrast_rule():
    stats = [_st(f"s{i}", 0.5) for i in range(36)] + [_st(f"a{i}", -0.5) for i in range(4)] + [_st("t", 0.0)]
    lab = label_shares(stats)
    assert lab["n_decisive"] == 40 and np.isclose(lab["near_tie"], 1 / 41) and np.isclose(lab["answer"], 4 / 41)
    assert contrast_sufficient(lab)  # minority label 4/40 = 10%
    stats3 = [_st(f"s{i}", 0.5) for i in range(37)] + [_st(f"a{i}", -0.5) for i in range(3)]
    assert not contrast_sufficient(label_shares(stats3))  # 3/40 < 10%
    assert not contrast_sufficient(label_shares([_st(f"s{i}", 0.5) for i in range(15)] +
                                                [_st(f"a{i}", -0.5) for i in range(14)]))  # 29 < 30 decisive


def test_differs_subset_is_auxiliary_and_all_states_stay_in_primary():
    stats = [_st("x", 0.5, differs=False, gain=0.0), _st("y", 0.5, differs=True, gain=1.0)]
    allb = cluster_bootstrap(stats, "guidance_gain", True, n_boot=50)
    sub = cluster_bootstrap(stats, "guidance_gain_differs", True, n_boot=50)
    assert allb["n_states"] == 2 and np.isclose(allb["mean"], 0.5)
    assert sub["n_states"] == 1 and sub["mean"] == 1.0


def test_primary_decision_gates():
    b = lambda lo: {"n_states": 50, "mean": lo + 0.1, "ci95": [lo, lo + 0.2]}
    lab_ok = {"n_states": 100, "n_decisive": 50, "search": 0.3, "answer": 0.2, "near_tie": 0.5,
              "shuffled_differs": 0.5}
    rep = lambda sel, gui, lab: {"f1": {"pi0|L1|all": {"selection_gain": b(sel), "guidance_gain": b(gui),
                                                        "correct_minus_none": b(-1), "guidance_gain_differs": b(1),
                                                        "labels": lab}}}
    assert primary_decision(rep(0.01, 0.01, lab_ok))["proceed_to_1b"]
    assert not primary_decision(rep(0.01, -0.01, lab_ok))["proceed_to_1b"]
    assert not primary_decision(rep(-0.01, 0.01, lab_ok))["proceed_to_1b"]
    thin = dict(lab_ok, search=0.48, answer=0.02)
    d = primary_decision(rep(0.01, 0.01, thin))
    assert not d["contrast_sufficient"] and d["guidance_gain_positive"] is None and not d["proceed_to_1b"]


def test_l0_confirm_pipeline_and_decision(tmp_path, env_factory):
    from chv.scripts.cf_l0_confirm import run_l0
    from chv.type_value import l0_confirm_decision
    qs = [Question(qid=f"{s}-{i}", question="What is the capital of France?", ground_truth={"target": ["Paris"]},
                   data_source=s) for s in ("nq", "hotpotqa") for i in range(3)]
    recs = run_l0("pi0", FakeTypePolicy(obey=True), env_factory, qs, tmp_path, seed=5)
    assert len(recs) == 6 and {r["layer"] for r in recs} == {0}
    assert all({"none", "fixed"} <= set(r["C"]) and len(r["C"]["fixed"]) == 8 for r in recs)
    assert all(set(r["C"]) == ({"none", "fixed", "correct", "shuffled"} if r["decisive"] else {"none", "fixed"})
               for r in recs)
    assert all(x["type"] == "search" for r in recs for x in r["C"]["fixed"])  # fixed = the search text
    for r in recs:  # paired: correct reuses the fixed executions exactly where the texts are identical
        assert r["correct_shares_fixed"] == (r["decisive"] and r["correct"] == "search")
        if r["correct_shares_fixed"]:
            assert r["C"]["correct"] == r["C"]["fixed"] and state_stats(r)["correct_minus_fixed"] == 0.0
    rep = full_report(recs, n_boot=50)
    c = rep["f1"]["pi0|L0|all"]
    assert c["correct_minus_fixed"].get("n_states", 0) == c["n_decisive"]  # every decisive state stays in
    d = l0_confirm_decision(rep)
    assert d["cell"] == "pi0|L0|all" and d["outcome"] in {"conditional", "generic", "not_replicated"}


def test_l0_confirm_decision_rule():
    from chv.type_value import l0_confirm_decision
    b = lambda lo: {"n_states": 50, "mean": lo + 0.1, "ci95": [lo, lo + 0.2]}
    rep = lambda g1, g2: {"f1": {"pi0|L0|all": {"correct_minus_none": b(g1), "correct_minus_fixed": b(g2),
                                                 "guidance_gain": b(0), "fixed_minus_none_dec": b(0),
                                                 "fixed_minus_none": b(0), "correct_minus_fixed_answer": b(0),
                                                 "selection_gain": b(0), "labels": {}}}}
    assert l0_confirm_decision(rep(0.01, 0.01))["outcome"] == "conditional"
    assert l0_confirm_decision(rep(0.01, -0.01))["outcome"] == "generic"
    assert l0_confirm_decision(rep(-0.01, 0.01))["outcome"] == "not_replicated"
    assert l0_confirm_decision(rep(-0.01, -0.01))["outcome"] == "not_replicated"
