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


def test_state_upper_bound_detects_state_specific_winners():
    from chv.scripts.state_upper_bound import upper_bound

    rng = np.random.default_rng(1)
    rows, null = [], []
    for s in range(20):
        true = rng.normal(0, 0.1, (8, 16))  # candidate x state effects, no candidate main effect
        for j in range(8):
            rows.append({"source_qid": f"s{s}", "ha_sel_A": (true[j] + rng.normal(0, .02, 16)).tolist(),
                         "ha_sel_B": (true[j] + rng.normal(0, .02, 16)).tolist()})
            null.append({"source_qid": f"s{s}", "ha_sel_A": rng.normal(0, .1, 16).tolist(),
                         "ha_sel_B": rng.normal(0, .1, 16).tolist()})
    assert upper_bound(rows, "ha")["ci95"][0] > 0.05
    r = upper_bound(null, "ha")
    assert r["ci95"][0] < 0 < r["ci95"][1]


def test_state_prompt_hides_siblings_and_adds_experience():
    from chv.fork import Fork, Sibling
    from chv.search_episode import Episode, Question, Turn
    from chv.writer_prompt import mentions_gold, state_prompt

    fk = Fork(fork_id="nq-1@0", qid="nq-1", data_source="nq", turn_index=0, prompt="p",
              state={"q": {"qid": "nq-1", "question": "Who wrote Dune?", "ground_truth": {"target": ["Frank Herbert"]},
                           "data_source": "nq"}, "turns": []},
              siblings=[Sibling("<search>SECRET_SIBLING</search>", "<search>SECRET_SIBLING</search>", [1.0])])
    src = Episode(q=Question("nq-2", "Who wrote Emma?", {"target": ["Jane Austen"]}, "nq"),
                  turns=[Turn("p", "<search>Emma author</search>", "<search>Emma author</search>", True, information="x")],
                  done=True, reward=1.0)
    p0, p1 = state_prompt(fk), state_prompt(fk, src)
    assert "Who wrote Dune?" in p0 and "first step" in p0 and "SECRET_SIBLING" not in p0 + p1
    assert "Past experience" not in p0 and "Who wrote Emma?" in p1 and "Past experience" in p1
    assert mentions_gold("Search for Frank Herbert's works.", ["Frank Herbert"]) and not mentions_gold("Search the author.", ["Frank Herbert"])
