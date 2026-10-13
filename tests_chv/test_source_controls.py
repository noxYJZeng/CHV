import numpy as np

from chv.scripts.derived_skills import FIXED_GENERIC_SKILL, shuffled_within_type
from chv.scripts.reliability import summarize
from chv.writer_prompt import no_experience_prompt


def test_shuffle_within_type_is_a_derangement():
    rows = [{"target_fork_id": f"{t}-{i}", "skill": f"skill {t}-{i}", "raw": ""} for t in ("nq", "hotpotqa") for i in range(5)]
    types = {r["target_fork_id"]: r["target_fork_id"].split("-")[0] for r in rows}
    out = shuffled_within_type(rows, types, seed=3)
    for r, o in zip(rows, out):
        assert o["skill"] != r["skill"] and o["skill"].split()[1].split("-")[0] == types[r["target_fork_id"]]
    assert sorted(o["skill"] for o in out) == sorted(r["skill"] for r in rows)
    assert len(FIXED_GENERIC_SKILL.split()) > 10


def test_no_experience_prompt_has_no_episode():
    p = no_experience_prompt("hotpotqa")
    assert "multi-hop" in p and "Interaction trajectory" not in p and '"episode_skill"' in p


def test_reliability_summary_separates_label_and_target_noise():
    rng = np.random.default_rng(0)
    rows = []
    for s in range(30):
        q = rng.normal(0, 0.1, 8)
        for j in range(8):
            # stable label noise-free quality on selection states, but validation states unrelated
            sel = 0.5 + q[j] + rng.normal(0, .01, 32)
            rows.append({"source_qid": f"s{s}", "ha_sel_full": sel.tolist(), "ha_sel_A": (sel + rng.normal(0, .01, 32)).tolist(),
                         "ha_sel_B": (sel + rng.normal(0, .01, 32)).tolist(), "ha_val_full": (0.5 + rng.normal(0, .1, 32)).tolist(),
                         "cov_sel_full": sel.tolist(), "cov_sel_A": sel.tolist(), "cov_sel_B": sel.tolist(),
                         "cov_val_full": rng.normal(0, .1, 32).tolist()})
    out = summarize(rows, [4, 32])
    assert out["n=32"]["ha"]["label_reliability_rho"] > 0.8
    assert abs(out["n=32"]["ha"]["target_sampling_rho"]) < 0.2
