import numpy as np

from chv.scripts.power_sim import calibrate, expected_gain, simulate, zscore
from chv.search_episode import Episode, Question, Turn
from chv.writer_prompt import MASK_TOKEN, answer_strings, copied_strings, mask_answers, writer_prompt


def _ep():
    q = Question(qid="hotpotqa:1", question="Who directed Finding Neverland?", ground_truth={"target": ["Marc Forster"]},
                 data_source="hotpotqa")
    turns = [Turn(prompt="Who directed Finding Neverland?", response="<search>Finding Neverland director</search>",
                  action="<search>Finding Neverland director</search>", valid=True,
                  information="Finding Neverland (2004) was directed by marc forster. Forsterling is a surname.",
                  information_raw="directed by Marc Forster"),
             Turn(prompt="...", response="<think>so</think><answer>Marc Forster</answer>", action="<answer>Marc Forster</answer>",
                  valid=True)]
    return Episode(q=q, turns=turns, done=True, reward=1.0)


def test_mask_answers_hides_gold_and_agent_answers():
    ep = _ep()
    m, n = mask_answers(ep)
    assert n == 4
    text = writer_prompt(m)
    assert "forster" not in text.lower().replace("forsterling", "")  # word-bounded: "Forsterling" is kept
    assert "Forsterling" in text and text.count(MASK_TOKEN) == 2  # step-1 observation and the answer response
    assert "episode_success: success" in text and "Finding Neverland" in text
    assert ep.turns[0].information.endswith("marc forster. Forsterling is a surname.")  # the original is unchanged
    # copying is still measured against the original episode
    assert copied_strings("Answer Marc Forster.", ep) == ["marc forster"]


def test_answer_strings_include_wrong_agent_answers():
    ep = _ep()
    ep.turns[1].action = "<answer>J. M. Barrie</answer>"
    assert answer_strings(ep) == ["Marc Forster", "J. M. Barrie"]
    m, _ = mask_answers(ep)
    assert "J. M. Barrie" not in m.turns[1].action and "Marc Forster" not in m.turns[0].information_raw


def test_zscore_constant_rows_are_zero():
    z = zscore(np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]]))
    assert np.allclose(z[0], 0) and np.isclose(z[1].mean(), 0) and np.isclose(z[1].std(), 1)


def test_power_simulation_calibrates_and_runs():
    rng = np.random.default_rng(0)
    M = (rng.random((40, 8, 32)) < rng.random((40, 8, 1))).astype(float)
    Z = zscore(M.mean(2))
    beta = calibrate(0.08, M, Z, 16, np.random.default_rng(1), reps=50)
    assert abs(expected_gain(beta, M, Z, 16, np.random.default_rng(2), 200) - 0.08) < 0.02
    strata = np.array(["nq", "hotpotqa"] * 20)
    alt = simulate(beta, M, Z, strata, 60, 16, 200, 5, np.random.default_rng(3))
    null = simulate(0.0, M, Z, strata, 60, 16, 200, 5, np.random.default_rng(3))
    assert abs(sum(alt["decisions"].values()) - 1) < 1e-9 and null["decisions"].get("supported", 0) == 0
    assert alt["delta_ha"]["p50"] > null["delta_ha"]["p50"]


def test_skill_stats_matches_sources_by_target(tmp_path):
    import json
    import subprocess
    import sys
    src = tmp_path / "src.jsonl"
    src.write_text(json.dumps({"target_fork_id": "t1", "source": _ep().to_dict()}) + "\n")
    old = {"writer": "sft", "target_fork_id": "t1", "skill": "Answer Marc Forster.", "parsed": True, "truncated": False,
           "copied": ["marc forster"]}  # older format: no source_qid
    new = {**old, "writer": "sft_masked", "skill": "Search first.", "copied": [], "n_masked": 4, "source_qid": "hotpotqa:1"}
    sk = tmp_path / "sk.jsonl"
    sk.write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n")
    out = tmp_path / "o.json"
    subprocess.run([sys.executable, "-m", "chv.scripts.skill_stats", "--sources", str(src), "--skills", str(sk),
                    "--out", str(out)], check=True, capture_output=True)
    rep = json.loads(out.read_text())
    assert rep["sft"]["source_gold_mentioned"] == 1.0 and rep["sft_masked"]["source_gold_mentioned"] == 0.0
    assert rep["sft_masked"]["sources_with_masking"] == 1.0 and "sources_with_masking" not in rep["sft"]
