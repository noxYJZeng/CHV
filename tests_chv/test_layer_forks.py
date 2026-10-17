from chv.fork import assign_layers, build_forks, layer_candidates, sample_layer_fork_episodes, state_layer
from chv.scripts.build_bank import layer_availability, within_pool_pairing
from chv.search_episode import Question, new_episode, run_episodes
from tests_chv.conftest import FakePolicy


def _qs(n_per=8):
    return [Question(qid=f"{s}-{i}", question="What is the capital of France?", ground_truth={"target": ["Paris"]},
                     data_source=s) for s in ("nq", "hotpotqa") for i in range(n_per)]


def test_layers_cover_post_retrieval_answer_decisions(question, env_factory):
    ep = run_episodes([new_episode(question)], FakePolicy(), env_factory, seed=0)[0]  # search, then answer
    assert len(ep.turns) == 2 and ep.turns[1].action.startswith("<answer>")
    assert [state_layer(ep, t) for t in range(2)] == [0, 1]
    assert layer_candidates(ep, 0) == [0] and layer_candidates(ep, 1) == [1] and layer_candidates(ep, 2) == []


def test_assign_layers_balanced_within_source():
    qs = _qs(8)
    a = assign_layers(qs, (1, 1, 2), seed=3)
    for s in ("nq", "hotpotqa"):
        got = [l for q, l in zip(qs, a) if q.data_source == s]
        assert sorted(got) == [0, 0, 1, 1, 2, 2, 2, 2]
    assert a == assign_layers(qs, (1, 1, 2), seed=3)


def test_unavailable_layer_recorded_and_forks_labelled(env_factory):
    qs = _qs(4)
    layers = assign_layers(qs, (1, 1, 2), seed=0)
    kept, eps, turns, tries, unavailable = sample_layer_fork_episodes(qs, layers, FakePolicy(), env_factory,
                                                                      seed=0, max_tries=2)
    assert {u["layer"] for u in unavailable} == {2} and len(unavailable) == layers.count(2)  # never searches twice
    forks = build_forks(eps, turns, FakePolicy(), env_factory, K=3, R=2, seed=1, layers=True)
    assert [f.layer for f in forks] == [layers[i] for i in kept]
    for f in forks:
        if f.layer == 1:  # siblings are answers: one-step, deterministic returns
            assert all(s.action.startswith("<answer>") and len(set(s.returns)) == 1 for s in f.siblings)
    av = layer_availability(qs, layers, kept)
    assert av["nq"]["2"]["found"] == 0 and av["nq"]["0"]["found"] == av["nq"]["0"]["assigned"]


def test_within_pool_pairing_same_source_no_self():
    qs = {q.qid: q for q in _qs(5)}
    p = within_pool_pairing(list(qs), qs, seed=1)
    assert set(p) == set(qs) and all(a != b and qs[a].data_source == qs[b].data_source for a, b in p.items())
    assert len(set(p.values())) == len(p)
