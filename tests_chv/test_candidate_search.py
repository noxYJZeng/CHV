import random

import numpy as np

from chv.fork import Fork, Sibling
from chv.scripts.candidate_search import pick_targets, spearman, split_halves, summarize


def test_split_and_pick_are_disjoint_and_cross_question():
    forks = [Fork(fork_id=f"{s}-{i}@0", qid=f"{s}-{i}", data_source=s, turn_index=0, state={}, prompt="p",
                  siblings=[Sibling("r", "a", [0.0])]) for s in ("nq", "hotpotqa") for i in range(40)]
    half = split_halves(forks)
    assert set(half.values()) == {"sel", "val"} and half == split_halves(forks)
    t = pick_targets(forks, half, "nq-3", "nq", 8, random.Random(0))
    sel, val = {f.fork_id for f in t["sel"]}, {f.fork_id for f in t["val"]}
    assert len(sel) == len(val) == 8 and not sel & val
    assert all(f.data_source == "nq" and f.qid != "nq-3" for f in t["sel"] + t["val"])


def test_spearman_and_summary():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    rng = np.random.default_rng(0)
    rows = []
    for s in range(20):
        q = rng.normal(0, 0.05, 8)  # a stable per-candidate quality seen by both sets
        for j in range(8):
            rows.append({"source_qid": f"s{s}", "ha_sel": 0.5 + q[j], "ha_val": 0.5 + q[j] + rng.normal(0, .005),
                         "cov_sel4": q[j]})
    out = summarize(rows)
    assert out["sel_val_spearman"] > 0.9 and out["within_source_rho"] > 0.9
    assert out["best_of_n_gain"] > 0 and out["best_of_n_gain_ci95"][0] > 0 and out["grpo4_top_agreement"] > 0.8
