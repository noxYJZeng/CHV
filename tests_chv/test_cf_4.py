import numpy as np
import pytest

from chv.cf_4_analysis import pilot_decision, pilot_report, relabel_report
from chv.cf_diag import decision_char, row_diag, summarize_rows


def test_decision_char_first_tag():
    assert decision_char("<think>x</think><search>q</search>") == len("<think>x</think><")
    assert decision_char("<think>search?</think><Answer>a</Answer>") == len("<think>search?</think><")
    assert decision_char("no tag") is None


def test_decision_index_with_offsets():
    transformers = pytest.importorskip("transformers")
    from chv.cf_diag import decision_index
    try:
        tok = transformers.AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    except Exception as e:
        pytest.skip(f"tokenizer unavailable: {e}")
    r = "<think>look up</think><answer>Paris</answer>"
    k = decision_index(tok, r)
    enc = tok(r, add_special_tokens=False, return_offsets_mapping=True)
    a, b = enc["offset_mapping"][k]
    assert a <= r.index("answer>") < b


def test_row_diag_alignment_and_summary():
    rows = [row_diag([0.0, 0.5, 0.0], 1, "answer", "answer", 0.1),   # chose guided, delta > 0: aligned
            row_diag([0.0, -0.4, 0.2], 1, "search", "answer", 0.1),  # chose other, delta < 0: aligned
            row_diag([0.0, 0.3], 1, "search", "answer", 0.1),        # chose other, delta > 0: not aligned
            row_diag([2.0, 0.0], None, "answer", "answer", 0.1),     # tag not found
            row_diag([0.1], None, "invalid", "search", 0.1)]
    assert np.isclose(rows[0]["aux_dec"], 0.05) and np.isclose(rows[3]["aux_abs_total"], 0.1)  # clipped at 1
    s = summarize_rows(rows)
    assert s["n_guided"] == 5 and s["n_valid"] == 4 and np.isclose(s["coverage"], 0.75)
    a = s["answer"]
    assert a["n"] == 3 and a["n_signal"] == 3 and np.isclose(a["aligned_share"], 2 / 3)
    assert np.isclose(a["chose_guided_share"], 1 / 3) and np.isclose(a["delta_dec_chose_guided"], 0.5)
    assert np.isclose(a["aux_mass_dec_share"], (0.05 + 0.04 + 0.03) / (0.05 + 0.06 + 0.03))
    assert s["search"]["n"] == 0


def _rows(d_grpo, d_pi0=0.3, n=30):
    out = []
    for sub in ("train", "heldout"):
        for i in range(n):
            q = f"{sub}{i}"
            out.append({"qid": q, "subset": sub, "data_source": "nq" if i % 2 else "hotpotqa", "policy": "pi0",
                        "D_ans": d_pi0 + 0.01 * (i % 3), "natural_answer_share": 0.1})
            for s in (17, 29, 43):
                out.append({"qid": q, "subset": sub, "data_source": "nq" if i % 2 else "hotpotqa",
                            "policy": f"grpo_s{s}", "D_ans": d_grpo[sub] + 0.02 * ((i + s) % 5 - 2),
                            "natural_answer_share": 0.0})
    return out


def test_relabel_outcomes():
    r = relabel_report(_rows({"train": 0.3, "heldout": 0.25}), n_boot=200)
    assert r["decision"]["outcome"] == "retained" and r["train"]["grpo"]["share_answer"] > 0.5
    r = relabel_report(_rows({"train": 0.3, "heldout": -0.1}), n_boot=200)
    assert r["decision"]["subsets"]["heldout"] == "vanished" and r["decision"]["outcome"] == "vanished"
    noisy = _rows({"train": 0.3, "heldout": 0.0})
    for x in noisy:
        if x["subset"] == "heldout" and x["policy"].startswith("grpo"):
            x["D_ans"] = 0.01 + (0.8 if int(x["qid"][7:]) % 2 else -0.75)
    r = relabel_report(noisy, n_boot=500)
    assert r["decision"]["subsets"]["heldout"] == "weakened" and r["decision"]["outcome"] == "weakened"
    assert np.isclose(r["train"]["grpo-pi0"]["mean"], r["train"]["grpo"]["mean"] - r["train"]["pi0"]["mean"])


def _diag(aligned=0.8, cov=1.0, n=30):
    g = {"n": n, "n_signal": n, "aligned_share": aligned, "chose_guided_share": 0.5, "abs_delta_dec_median": 0.1,
         "abs_delta_other_mean": 0.01, "aux_mass_dec_share": 0.2}
    return {"n_guided": 2 * n, "n_valid": 2 * n, "coverage": cov, "answer": dict(g), "search": dict(g)}


def _log(valid=(0.99,) * 5, turns=(2.0,) * 5, em=(0.25,) * 5, ratio=0.3, aligned=0.8, cov=1.0):
    return [{"update": u, "valid_rate": valid[u], "turns": turns[u], "em": em[u], "f1": em[u], "kl": 0.0,
             "grad_norm": 1.0, "grad_split": {"ratio": ratio, "grpo_norm": 1.0, "aux_norm": ratio, "cos": 0.0},
             "cf_diag": _diag(aligned, cov)} for u in range(5)]


def test_pilot_rule():
    assert pilot_report(_log(), "cond")["stable"]
    assert not pilot_report(_log(valid=(0.99, 0.98, 0.9, 0.95, 0.99)), "cond")["checks"]["S1_valid"]
    assert not pilot_report(_log(turns=(2.0, 2.2, 2.4, 2.8, 3.0)), "cond")["checks"]["S2_turns"]
    assert not pilot_report(_log(em=(0.25, 0.25, 0.2, 0.15, 0.1)), "fixed")["checks"]["S3_em"]
    assert not pilot_report(_log(ratio=1.5), "fixed")["checks"]["S4_grad"]
    assert not pilot_report(_log(cov=0.9), "fixed")["checks"]["S5_coverage"]
    assert not pilot_report(_log(aligned=0.4), "cond")["checks"]["S6_direction"]
    assert not pilot_report(_log()[:4], "cond")["stable"]
    d = pilot_decision({"cond": pilot_report(_log(), "cond"), "fixed": pilot_report(_log(ratio=2.0), "fixed")})
    assert d["stable"] == {"cond": True, "fixed": False} and not d["stability_passed"]


def test_vllm_lora_ids_are_unique_per_path():
    from chv.policy_vllm import VLLMPolicy

    p = VLLMPolicy.__new__(VLLMPolicy)  # no engine needed for the id bookkeeping
    a, b = p._lora_id("runs/s17", None), p._lora_id("runs/s29", None)
    assert a != b and p._lora_id("runs/s17", None) == a
    assert p._lora_id("sync/v1", 1) == 1 and p._lora_id("sync/v2", 2) == 2  # explicit ids (training sync)
    with pytest.raises(ValueError):
        p._lora_id("sync/other", 1)


def test_pilot_rule_over_30_updates():
    n = 30
    log = [{"update": u, "valid_rate": 0.99, "turns": 2.0, "em": 0.25 + 0.004 * u, "f1": 0.3, "kl": 0.0, "grad_norm": 1.0,
            "grad_split": {"ratio": 0.1, "grpo_norm": 1.0, "aux_norm": 0.1, "cos": 0.0}, "cf_diag": _diag()} for u in range(n)]
    assert pilot_report(log, "cond")["stable"]
    log[20]["valid_rate"] = 0.9  # a drop after update 4 is caught
    assert not pilot_report(log, "cond")["checks"]["S1_valid"]


def test_probs_report():
    from chv.cf_4_analysis import prob_record, probs_report

    r = prob_record(np.log(0.6), np.log(0.2))
    assert np.isclose(r["p_answer_rel"], 0.25) and np.isclose(r["logodds_answer"], np.log(0.2 / 0.6))

    def ev(pa):
        rows = [{"qid": f"a{i}", "decisive": True, "label": "answer", **prob_record(np.log(1 - pa), np.log(pa))}
                for i in range(10)]
        rows += [{"qid": f"s{i}", "decisive": True, "label": "search", **prob_record(np.log(0.9), np.log(0.1))}
                 for i in range(10)]
        rows += [{"qid": f"t{i}", "decisive": False, "label": None, **prob_record(np.log(0.9), np.log(0.1))}
                 for i in range(5)]
        return {"heldout": rows}
    rep = probs_report({"cond": [ev(0.3)] * 3, "fixed": [ev(0.1)] * 3, "pi0": [ev(0.05)]}, n_boot=100)
    c = rep["comparisons"]["cond-fixed"]["p_answer_rel|answer"]
    assert np.isclose(c["diff"], 0.2) and all(x > 0 for x in c["per_seed"])
    assert np.isclose(rep["comparisons"]["cond-fixed"]["p_answer_rel|search"]["diff"], 0.0)
    assert "grpo-pi0" not in rep["comparisons"] and np.isclose(rep["levels"]["pi0"]["p_answer|answer"], 0.05)


def test_fit_report_rule():
    from chv.cf_5_analysis import fit_report

    def log(p_ans, turns=2.0):
        return [{"update": u, "valid_rate": 0.99, "turns": turns, "em": 0.25 + 0.003 * u, "kl": 0.0, "grad_norm": 1.0,
                 "dp_loss": 0.1, "grad_split": {"ratio": 0.5},
                 "dp_fit": {"answer": {"p_answer_rel": p_ans * u / 30}, "search": {"p_answer_rel": 0.01}}}
                for u in range(30)]

    def fin(a, s):
        return {"answer": {"p_answer_rel": a}, "search": {"p_answer_rel": s}}
    logs = {"distill_correct": log(0.6), "distill_fixed": log(0.0), "label": log(0.9)}
    finals = {"distill_correct": fin(0.6, 0.02), "distill_fixed": fin(0.01, 0.01), "label": fin(0.9, 0.2)}
    teacher = {"distill_correct": {"answer": {"p_answer_rel": 0.8}}, "distill_fixed": {"answer": {"p_answer_rel": 0.02}}}
    r = fit_report(logs, finals, teacher)
    assert r["distill_correct"]["channel_established"] and r["distill_fixed"]["channel_established"] is None
    assert not r["label"]["channel_established"] and not r["label"]["checks"]["F3_search_low"]  # answers everywhere
    assert r["distill_correct"]["p_answer_rel"]["answer"][-1] == 0.6 and len(r["distill_correct"]["p_answer_rel"]["answer"]) == 31
    finals["distill_correct"] = fin(0.3, 0.02)  # below half the teacher's 0.8
    assert not fit_report(logs, finals, teacher)["distill_correct"]["checks"]["F1_teacher"]
