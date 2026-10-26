"""Search-QA episodes in exactly the format SEED trains on.

SEED's search agent sees a fresh prompt every turn: the question plus the last
``history_length`` (action, information) records, formatted by ``SearchMemory``
and ``SEARCH_TEMPLATE``. A state is therefore fully described by the question and
the list of previous turns, so restoring a fork state means rebuilding that prompt
and replaying the env's chat history (no retrieval calls are repeated).

Everything here reuses SEED's own templates, projection, environment and reward so
that bank construction matches the training-time format.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence

from omegaconf import OmegaConf

from agent_system.environments.env_package.search.projection import search_projection
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv
from agent_system.environments.prompts.search import SEARCH_TEMPLATE, SEARCH_TEMPLATE_NO_HIS

HISTORY_LENGTH = 4
MAX_TURNS = 4


@dataclass
class Turn:
    prompt: str  # observation text shown to the policy (before the chat template)
    response: str  # raw generated text
    action: str  # projected action: "<search>q</search>", "<answer>a</answer>" or ""
    valid: bool
    information: str = ""  # env observation after this action, as stored in SEED's memory
    information_raw: str = ""  # same observation as kept in the env chat history


@dataclass
class Question:
    qid: str
    question: str
    ground_truth: Dict  # {"target": [...]} as in the Search-R1 parquet
    data_source: str


@dataclass
class Episode:
    q: Question
    turns: List[Turn] = field(default_factory=list)
    done: bool = False
    reward: Optional[float] = None

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> "Episode":
        return Episode(q=Question(**d["q"]), turns=[Turn(**t) for t in d["turns"]], done=d["done"], reward=d["reward"])


def build_prompt(question: str, turns: Sequence[Turn], history_length: int = HISTORY_LENGTH) -> str:
    """Replicates SearchEnvironmentManager.build_text_obs + SearchMemory.fetch."""
    if not turns or history_length <= 0:
        return SEARCH_TEMPLATE_NO_HIS.format(task_description=question)
    recent = list(turns)[-history_length:]
    start_idx = len(turns) - len(recent)
    lines = [f"Step {start_idx + j + 1}:{t.action} {t.information}\n" for j, t in enumerate(recent)]
    return SEARCH_TEMPLATE.format(task_description=question, memory_context="\n".join(lines), step_count=len(turns))


class Policy(Protocol):
    def generate(self, prompts: List[str], n: int = 1, temperature: float = 1.0, seed: Optional[int] = None) -> List[List[str]]:
        """Return ``n`` sampled responses for every prompt (observation text, no chat template)."""


def make_env_config(search_url: str, topk: int = 3, timeout: int = 30):
    return OmegaConf.create({"search_url": search_url, "topk": topk, "timeout": timeout, "log_requests": False})


class EnvFactory:
    """Creates SEED SearchEnv instances restored to an episode prefix."""

    def __init__(self, search_url: str, topk: int = 3, timeout: int = 30, max_turns: int = MAX_TURNS, env_cls=SearchEnv):
        self.cfg = make_env_config(search_url, topk, timeout)
        self.max_turns = max_turns
        self.env_cls = env_cls

    def restore(self, ep: Episode):
        env = self.env_cls(copy.deepcopy(self.cfg))
        env.reset({"ground_truth": ep.q.ground_truth, "max_turns": self.max_turns, "data_source": ep.q.data_source})
        history = []
        for t in ep.turns:
            history.append({"role": "assistant", "content": t.action})
            if t.information_raw:
                history.append({"role": "user", "content": t.information_raw})
        env.chat_history = history
        env.turns = len(ep.turns)
        env.done = ep.done
        return env


class RetrieverError(RuntimeError):
    """The search tool returned an error string instead of passages; never train or build banks on it."""


# SEED's SearchToolGroup reports retriever failures as ordinary observations; these are its messages.
_RETRIEVER_ERRORS = ('"result": "Search error', '"result": "Search request failed')


def _step(env, ep: Episode, prompt: str, response: str) -> None:
    actions, valids = search_projection([response])
    action = actions[0]
    out = env.step(action)
    obs = out["observations"]
    raw = obs[0]["content"] if obs else ""
    if any(m in raw for m in _RETRIEVER_ERRORS):
        raise RetrieverError(f"retriever failed for {ep.q.qid}: {raw[:300]}")
    ep.turns.append(Turn(prompt=prompt, response=response, action=action, valid=bool(valids[0]),
                         information=raw.strip(), information_raw=raw))
    if out["done"]:
        ep.done = True
        ep.reward = float(out["reward"])


def run_episodes(
    episodes: List[Episode],
    policy: Policy,
    env_factory: EnvFactory,
    forced_first: Optional[List[Optional[str]]] = None,
    temperature: float = 1.0,
    seed: Optional[int] = None,
    max_workers: int = 64,
    history_length: int = HISTORY_LENGTH,
    seeds: Optional[List[int]] = None,
) -> List[Episode]:
    """Continue every (possibly partial) episode to termination, in place.

    ``forced_first[i]``, if given, is used as episode i's next response instead of a sample;
    this is how a sibling action is fixed at a fork state.
    ``seeds[i]``, if given, fixes episode i's own sampling: its request at loop step s uses seed
    ``seeds[i] + s``, whatever else is in the batch (``seed`` is then ignored). The policy must accept ``seeds``.
    """
    envs = [env_factory.restore(ep) for ep in episodes]
    forced = list(forced_first) if forced_first is not None else [None] * len(episodes)
    step_no = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while True:
            active = [i for i, ep in enumerate(episodes) if not ep.done]
            if not active:
                break
            prompts = {i: build_prompt(episodes[i].q.question, episodes[i].turns, history_length) for i in active}
            to_sample = [i for i in active if forced[i] is None]
            responses: Dict[int, str] = {i: forced[i] for i in active if forced[i] is not None}
            if to_sample and seeds is not None:
                outs = policy.generate([prompts[i] for i in to_sample], n=1, temperature=temperature,
                                       seeds=[seeds[i] + step_no for i in to_sample])
                responses.update({i: o[0] for i, o in zip(to_sample, outs)})
            elif to_sample:
                step_seed = None if seed is None else seed + step_no
                outs = policy.generate([prompts[i] for i in to_sample], n=1, temperature=temperature, seed=step_seed)
                responses.update({i: o[0] for i, o in zip(to_sample, outs)})
            for i in active:
                forced[i] = None
            list(pool.map(lambda i: _step(envs[i], episodes[i], prompts[i], responses[i]), active))
            step_no += 1
    return episodes


def new_episode(q: Question) -> Episode:
    return Episode(q=q)


def prefix(ep: Episode, t: int) -> Episode:
    """The partial episode before turn ``t`` (a fork state)."""
    return Episode(q=ep.q, turns=copy.deepcopy(ep.turns[:t]), done=False, reward=None)
