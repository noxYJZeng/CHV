import random

from agent_system.environments.prompts.search import SEARCH_TEMPLATE
from agent_system.memory import SearchMemory

from chv.fork import build_forks, fork_candidates, select_fork_turn
from chv.search_episode import Turn, build_prompt, new_episode, run_episodes
from tests_chv.conftest import FakePolicy


def test_build_prompt_matches_seed_memory_format():
    turns = [Turn("p", "r", f"<search>q{i}</search>", True, information=f"<information>d{i}</information>")
             for i in range(6)]
    mem = SearchMemory()
    mem.reset(batch_size=1)
    for t in turns:
        mem.store({"search": [t.action], "information": [t.information]})
    ctx, _ = mem.fetch(4, obs_key="information", action_key="search")
    expected = SEARCH_TEMPLATE.format(task_description="Q?", memory_context=ctx[0], step_count=len(mem[0]))
    assert build_prompt("Q?", turns) == expected


def test_episode_runs_to_answer_with_em_reward(question, env_factory):
    eps = run_episodes([new_episode(question) for _ in range(20)], FakePolicy(0.5), env_factory, seed=1)
    for ep in eps:
        assert ep.done and len(ep.turns) == 2
        assert ep.turns[0].action.startswith("<search>") and ep.turns[0].information.startswith("<information>")
        assert ep.reward == (1.0 if "Paris" in ep.turns[1].action else 0.0)


def test_max_turn_cap(question, env_factory):
    class Searcher:
        def generate(self, prompts, n=1, temperature=1.0, seed=None):
            return [["<search>again</search>"] * n for _ in prompts]

    ep = run_episodes([new_episode(question)], Searcher(), env_factory)[0]
    assert ep.done and len(ep.turns) == 4 and ep.reward == 0.0


def test_forks_keep_prefix_and_fix_first_action(question, env_factory):
    pol = FakePolicy(0.5)

    class TwoSearch(FakePolicy):  # search twice so that turn 0 is a non-final search decision
        def generate(self, prompts, n=1, temperature=1.0, seed=None):
            out = super().generate(prompts, n, temperature, seed)
            return [[r if "already taken 1 step" not in p else "<search>more</search>" for r in row]
                    for p, row in zip(prompts, out)]

    ep = run_episodes([new_episode(question)], TwoSearch(), env_factory, seed=3)[0]
    assert fork_candidates(ep) == [0, 1]
    t = select_fork_turn(ep, random.Random(42))
    forks = build_forks([ep], [t], pol, env_factory, K=4, R=3, seed=7, outcome_R=2)
    f = forks[0]
    assert len(f.siblings) == 4
    assert all(len(s.returns) == 3 and len(s.outcome_returns) == 2 for s in f.siblings)
    assert f.state["turns"] == [vars(x) for x in ep.turns[:t]]
    assert f.returns_matrix().shape == (4, 3)


def test_retriever_error_fails_fast(question, env_factory):
    import pytest

    from chv.search_episode import RetrieverError
    from tests_chv.conftest import FakeSearchEnv

    class Broken(FakeSearchEnv):
        def _execute_tool(self, g, n, q):
            return '\n<information>{"result": "Search error: connection refused"}</information>\n'

    env_factory.env_cls = Broken
    with pytest.raises(RetrieverError):
        run_episodes([new_episode(question)], FakePolicy(0.5), env_factory, seed=0)


def test_sample_fork_episodes_retries_then_excludes(env_factory):
    from chv.fork import sample_fork_episodes
    from chv.search_episode import Question

    qs = [Question(f"nq-{i}", f"q{i}?", {"target": ["Paris"]}, "nq") for i in range(3)]

    class Policy:
        """q0 always searches twice; q1 answers directly on the first try only; q2 always answers directly."""

        def __init__(self):
            self.first = set()

        def generate(self, prompts, n=1, temperature=1.0, seed=None):
            out = []
            for p in prompts:
                q = p.split("Your question: ")[1].split("\n")[0]
                steps = 0 if "already taken" not in p else int(p.split("already taken ")[1].split(" ")[0])
                direct = q == "q2?" or (q == "q1?" and q not in self.first)
                if steps == 0:
                    self.first.add(q)
                if direct or steps >= 2:
                    out.append(["<answer>Paris</answer>"] * n)
                else:
                    out.append([f"<search>s{steps}</search>"] * n)
            return out

    eps, turns, tries, excluded = sample_fork_episodes(qs, Policy(), env_factory, seed=0, max_tries=3)
    assert [e.q.qid for e in eps] == ["nq-0", "nq-1"] and tries == [1, 2]
    assert all(t in (0, 1) for t in turns)
    assert excluded == [{"qid": "nq-2", "reason": "no non-final search decision", "tries": 3, "n_turns_last": 1}]


def test_forks_store_continuation_answers(question, env_factory):
    from chv.fork import build_forks
    from tests_chv.conftest import FakePolicy

    class TwoSearch(FakePolicy):
        def generate(self, prompts, n=1, temperature=1.0, seed=None):
            out = super().generate(prompts, n, temperature, seed)
            return [[r if "already taken 1 step" not in p else "<search>more</search>" for r in row]
                    for p, row in zip(prompts, out)]

    ep = run_episodes([new_episode(question)], TwoSearch(), env_factory, seed=3)[0]
    f = build_forks([ep], [0], FakePolicy(0.5), env_factory, K=3, R=4, seed=7, outcome_R=2)[0]
    for s in f.siblings:
        assert len(s.answers) == 6 and set(s.answers) <= {"Paris", "Lyon"}
        assert s.returns == [1.0 if a == "Paris" else 0.0 for a in s.answers[:4]]
