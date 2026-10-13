import numpy as np
import pandas as pd

from chv.scorer import scored_span
from chv.search_episode import Episode, Question, Turn
from chv.splits import load_questions, make_splits
from chv.writer_prompt import copied_strings, parse_skill, writer_prompt


def _fake_parquet(tmp_path, n_per=800):
    rows = []
    for src in ("nq", "hotpotqa"):
        for i in range(n_per):
            rows.append({"data_source": src, "extra_info": {"index": i, "question": f"{src} q{i}?"},
                         "reward_model": {"ground_truth": {"target": np.array([f"a{i}"])}},
                         "env_kwargs": {"question": f"{src} q{i}?"}})
    path = tmp_path / "train.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


def test_splits_partition_and_pairing(tmp_path):
    qs = load_questions(str(_fake_parquet(tmp_path)))
    s = make_splits(qs, seed=42)
    pools = s["pools"]
    assert {k: len(v) for k, v in pools.items() if k != "train"} == s["sizes"]
    ids = [q for p in pools.values() for q in p]
    assert len(ids) == len(set(ids)) == 1600
    src = dict(zip(qs.qid, qs.data_source))
    for split in ("dev", "audit"):
        pairs = s["pairs"][split]
        assert set(pairs) == set(pools[f"{split}_target"]) and set(pairs.values()) == set(pools[f"{split}_source"])
        assert all(src[t] == src[q] and t != q for t, q in pairs.items())
    assert make_splits(qs, seed=42) == s  # deterministic


def test_scored_span_follows_projection():
    r = "<think>x</think><search> who wrote it </search> trailing <answer>no</answer>"
    s, e = scored_span(r)
    assert r[s:e] == " who wrote it "
    r2 = "<think>x</think><answer>Paris</answer>"
    s, e = scored_span(r2)
    assert r2[s:e] == "Paris"
    assert scored_span("<think>only thinking</think>") is None


def test_writer_prompt_and_copy_detection():
    ep = Episode(q=Question("nq-1", "Who directed Finding Neverland?", {"target": ["Marc Forster"]}, "nq"),
                 turns=[Turn("obs", "<search>director Finding Neverland</search>", "<search>director Finding Neverland</search>", True)],
                 done=True, reward=1.0)
    p = writer_prompt(ep)
    assert "episode_success: success" in p and "Who directed Finding Neverland?" in p
    assert parse_skill('Sure! {"episode_skill": "Search the film title, then the director."}') == \
        "Search the film title, then the director."
    assert parse_skill("no json here") is None
    assert copied_strings("Search for Finding Neverland, answer Marc Forster.", ep) == ["marc forster", "finding neverland"]
    assert copied_strings("Search the title first, then its director.", ep) == []


def test_stratified_limit_mixes_sources():
    from chv.scripts.build_bank import stratified_limit
    from chv.search_episode import Question

    pool = [Question(f"hotpotqa-{i}", "q", {"target": ["a"]}, "hotpotqa") for i in range(50)] + \
           [Question(f"nq-{i}", "q", {"target": ["a"]}, "nq") for i in range(50)]
    out = stratified_limit(pool, 21, seed=42)
    assert len(out) == 21 and sum(q.data_source == "nq" for q in out) == 10
    assert out == stratified_limit(pool, 21, seed=42) and [pool.index(q) for q in out] == sorted(pool.index(q) for q in out)
