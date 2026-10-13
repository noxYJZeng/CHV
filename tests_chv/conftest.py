import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv  # noqa: E402

from chv.search_episode import EnvFactory, Question  # noqa: E402


class FakeSearchEnv(SearchEnv):
    """SEED's SearchEnv with the HTTP retriever replaced by a deterministic stub."""

    def _execute_tool(self, tool_group_name, tool_name, tool_input):
        query = tool_input[0] if tool_input else None
        if query is None:
            return None
        return f'\n<information>{{"result": "Doc 1: about {query.strip()}\\n"}}</information>\n'


class FakePolicy:
    """Searches once, then answers 'Paris' or 'Lyon' at random (seeded)."""

    def __init__(self, p_correct=0.5):
        self.p = p_correct
        self.calls = 0

    def generate(self, prompts, n=1, temperature=1.0, seed=None, **kw):
        rng = random.Random(seed if seed is not None else self.calls)
        self.calls += 1
        outs = []
        for prompt in prompts:
            steps = re.search(r"already taken (\d+) step", prompt)
            k = int(steps.group(1)) if steps else 0
            row = []
            for _ in range(n):
                if k == 0:
                    row.append(f"<think>look up</think><search>capital {rng.randint(0, 9)}</search>")
                else:
                    ans = "Paris" if rng.random() < self.p else "Lyon"
                    row.append(f"<think>done</think><answer>{ans}</answer>")
            outs.append(row)
        return outs


@pytest.fixture
def env_factory():
    return EnvFactory(search_url="http://unused:0/retrieve", env_cls=FakeSearchEnv)


@pytest.fixture
def question():
    return Question(qid="nq-1", question="What is the capital of France?", ground_truth={"target": ["Paris"]},
                    data_source="nq")
