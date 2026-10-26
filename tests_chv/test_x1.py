import random
import re

import numpy as np

from chv import x1
from chv.search_episode import new_episode, run_episodes


def test_a_table_merges_answers_aggregates_queries_and_hides_leaks():
    actions = ["<answer>Paris</answer>", "<answer>Lyon</answer>", "<search>Capital  of France</search>",
               "<search>capital of france</search>", "<search>Paris mayor</search>", "garbage"]
    f1 = [[1.0] * 8, [0.0] * 8, [0.5] * 8, [0.25] * 8, [0.9] * 8, [1.0] * 8]
    t = x1.a_table(actions, f1, candidates=["Paris", "Lyon"], visible="Question: capital of France?")
    rows = {(r["kind"], r["query"], r["label"]): r for r in t["rows"]}
    assert t["n_invalid"] == 1
    ans = rows[("answer", None, x1.ANSWER)]  # one row; answer text never shown
    assert ans["count"] == 2 and abs(ans["mean_f1"] - 0.5) < 1e-9
    q = rows[("search", "Capital  of France", None)]  # first raw form, case/space-deduplicated
    assert q["count"] == 2 and abs(q["mean_f1"] - 0.375) < 1e-9
    assert rows[("search", None, x1.HIDDEN)]["count"] == 1  # "Paris" is not visible in the state
    assert [r["mean_f1"] for r in t["rows"]] == sorted([r["mean_f1"] for r in t["rows"]], reverse=True)
    text = x1.table_text(t["rows"])
    assert "Paris" not in text and "Lyon" not in text


def test_visible_answer_string_is_not_a_leak():
    t = x1.a_table(["<search>Paris mayor</search>"], [[0.5] * 8], ["Paris"], visible="Doc: Paris is a city")
    assert t["rows"][0]["query"] == "Paris mayor"
    ok = x1.check_advice('{"advice": "Search the Paris mayor list."}', lambda s: len(s.split()), ["Paris"],
                         "Doc: Paris is a city")
    assert ok["status"] == "ok"


def test_check_advice_statuses():
    n = lambda s: len(s.split())
    assert x1.check_advice("no json", n, [], "")["status"] == "parse"
    assert x1.check_advice('{"advice": ""}', n, [], "")["status"] == "parse"
    assert x1.check_advice('<think>x</think>{"advice": "search for the birth year"}', n, [], "")["status"] == "ok"
    assert x1.check_advice('{"advice": "' + "w " * 65 + '"}', n, [], "")["status"] == "long"
    assert x1.check_advice('{"advice": "the answer is Lyon"}', n, ["Lyon"], "Question: x")["status"] == "leak"


def test_writer_prompt_contains_state_and_table():
    turns = [{"action": "<search>q1</search>", "information": "<information>doc</information>"}]
    p = x1.writer_prompt("Who?", turns, [{"kind": "search", "query": "q2", "label": None, "count": 3, "mean_f1": 0.5}])
    assert "Who?" in p and "<search>q1</search>" in p and 'search "q2": chosen in 3 of 8 trials, mean F1 0.50' in p
    assert '{"advice": "string"}' in p


def test_schedule_shared_and_covering():
    s = x1.schedule(100, 40, 32, 17)
    assert len(s) == 40 and all(len(b) == 32 for b in s)
    flat = [i for b in s for i in b]
    assert sorted(flat[:100]) == list(range(100))  # first pass is a permutation
    assert s == x1.schedule(100, 40, 32, 17)


def test_exec_seeds_unique_and_disjoint():
    seeds = [x1.exec_seed(u, b, e) for u in range(40) for b in range(32) for e in range(4)]
    assert len(set(seeds)) == len(seeds)
    assert min(np.diff(sorted(seeds))) >= x1.SEED_STRIDE
    dev_lo = 810_000 * 1_000_003
    assert max(seeds) + x1.SEED_STRIDE < dev_lo


class SeededPolicy:
    """Outcome depends only on the per-request seed, never on the prompt or the batch."""

    def generate(self, prompts, n=1, temperature=1.0, seed=None, seeds=None, **kw):
        assert seeds is not None and len(seeds) == len(prompts)
        out = []
        for p, s in zip(prompts, seeds):
            rng = random.Random(s)
            k = int(re.search(r"already taken (\d+) step", p).group(1)) if "already taken" in p else 0
            out.append([f"<search>q{rng.randint(0, 9)}</search>" if k == 0 else
                        f"<answer>{'Paris' if rng.random() < 0.5 else 'Lyon'}</answer>"])
        return out


def test_run_episodes_seeds_independent_of_batch(env_factory, question):
    pol = SeededPolicy()
    alone = run_episodes([new_episode(question)], pol, env_factory, seeds=[1234])
    mixed = run_episodes([new_episode(question) for _ in range(3)], pol, env_factory, seeds=[7, 1234, 99])
    assert [t.response for t in alone[0].turns] == [t.response for t in mixed[1].turns]


def test_execute_advice_pairs_seeds_across_advices(env_factory, question):
    from chv.scripts.x1 import _execute_advice
    from chv.search_episode import prefix

    pol = SeededPolicy()
    pol.lora = "exec"

    class Engine:
        def generate(self, prompts, n=1, temperature=1.0, lora_path=None, seeds=None, **kw):
            assert lora_path == "exec"
            return pol.generate(prompts, n, temperature, seeds=seeds)

    st = run_episodes([new_episode(question)], pol, env_factory, seeds=[5])[0]
    s1 = prefix(st, 1)
    res = _execute_advice(Engine(), pol, env_factory, [s1] * 4, ["advice A", "advice B", "advice A", "advice B"],
                          [11, 11, 22, 22])
    assert res[0]["f1"] == res[1]["f1"] and res[2]["f1"] == res[3]["f1"]  # same seeds -> same outcome here
    assert all(r["type"] in ("search", "answer") for r in res)


def test_analyze_decision_needs_both():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        base = rng.random()
        r = {"best_type": "search" if i % 2 else "answer"}
        for m in ("f1", "em"):
            r[f"{m}_none"] = base
            r[f"{m}_dtext"] = base
            r[f"{m}_s0"] = base
            r[f"{m}_sftc"] = base + 0.05
            r[f"{m}_chv"] = base + 0.05 + rng.normal(0, 0.01)
            r[f"{m}_dact"] = base + 0.1
        rows.append(r)
    rep = x1.analyze(rows, n_boot=2000)
    assert rep["f1"]["comparisons"]["chv-none"]["all"]["ci95"][0] > 0
    assert rep["decision"]["draft_confirmation"] is False  # CHV - SFT-continue is ~0


def test_sft_updates_reduce_loss_and_touch_only_lora(tmp_path):
    import pytest
    import torch

    try:
        import transformers
        from peft import LoraConfig, get_peft_model

        TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        tok = transformers.AutoTokenizer.from_pretrained(TINY)
        base = transformers.AutoModelForCausalLM.from_pretrained(TINY)
    except Exception as e:  # offline
        pytest.skip(f"tiny model unavailable: {e}")
    from chv.scripts import x1 as s

    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    ex = [([1, 2, 3, 4], [5, 6, 7]), ([1, 2, 9], [8, 8])]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    s._sft_updates(model, tok, opt, [ex] * 20 + [[]], tmp_path / "log.jsonl", "t")
    import json as _j

    log = [_j.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert log[-2]["loss"] < log[0]["loss"] and log[-1]["n"] == 0
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
