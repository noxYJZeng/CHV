"""Fork states, sibling actions and Monte Carlo continuation returns."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

from chv.search_episode import Episode, EnvFactory, Policy, build_prompt, prefix, run_episodes


def final_answer(ep: Episode) -> str:
    """Text inside the episode's last <answer> tag ('' if it never answered), as SEED's EM scorer extracts it."""
    import re

    text = "".join(t.action for t in ep.turns)
    found = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return found[-1].strip() if found else ""


def fork_candidates(ep: Episode) -> List[int]:
    """Non-final search decisions: turns whose action is a search and that are not the last turn."""
    return [t for t, turn in enumerate(ep.turns[:-1]) if turn.action.startswith("<search>")]


def select_fork_turn(ep: Episode, rng: random.Random) -> Optional[int]:
    cands = fork_candidates(ep)
    return rng.choice(cands) if cands else None


def sample_fork_episodes(questions, policy, env_factory, seed: int, select_seed: int = 42, max_tries: int = 4,
                         temperature: float = 1.0):
    """One pi_0 episode per question with a selected fork turn. Questions whose episode has no non-final
    search decision are re-sampled (new seed) up to ``max_tries`` times, then excluded.

    Returns (episodes, turns, tries, excluded) with episodes/turns/tries aligned to the kept questions in
    their original order.
    """
    from chv.search_episode import new_episode, run_episodes

    rng = random.Random(select_seed)
    found = {}
    pending = list(range(len(questions)))
    last_len = {}
    for attempt in range(max_tries):
        eps = run_episodes([new_episode(questions[i]) for i in pending], policy, env_factory,
                           temperature=temperature, seed=seed + 1_000 * attempt)
        still = []
        for i, ep in zip(pending, eps):
            t = select_fork_turn(ep, rng)
            if t is None:
                still.append(i)
                last_len[i] = len(ep.turns)
            else:
                found[i] = (ep, t, attempt + 1)
        pending = still
        if not pending:
            break
    kept = sorted(found)
    excluded = [{"qid": questions[i].qid, "reason": "no non-final search decision", "tries": max_tries,
                 "n_turns_last": last_len[i]} for i in pending]
    return ([found[i][0] for i in kept], [found[i][1] for i in kept], [found[i][2] for i in kept], excluded)


@dataclass
class Sibling:
    response: str
    action: str
    returns: List[float]  # R continuation rewards (EM)
    outcome_returns: List[float] = field(default_factory=list)  # independent outcome-check bank
    env_steps: int = 0  # environment steps used by all continuations of this sibling
    answers: List[str] = field(default_factory=list)  # final answer text of every continuation (returns, then outcome)

    @property
    def G(self) -> float:
        return float(np.mean(self.returns)) if self.returns else float("nan")


@dataclass
class Fork:
    fork_id: str
    qid: str
    data_source: str
    turn_index: int
    state: Dict  # Episode.to_dict() of the prefix
    prompt: str  # observation text at the fork state
    siblings: List[Sibling]

    def returns_matrix(self) -> np.ndarray:
        return np.array([s.returns for s in self.siblings], dtype=float)  # K x R

    def to_dict(self) -> Dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict) -> "Fork":
        sibs = [Sibling(**s) for s in d["siblings"]]
        return Fork(**{**d, "siblings": sibs})


def build_forks(
    episodes: List[Episode],
    turn_indices: List[int],
    policy: Policy,
    env_factory: EnvFactory,
    K: int,
    R: int,
    seed: int,
    outcome_R: int = 0,
    temperature: float = 1.0,
) -> List[Fork]:
    """For each (episode, turn) sample K sibling turns at the fork state and continue each R times.

    Continuations use the frozen policy without any skill. ``outcome_R`` extra continuations per
    sibling are run with a disjoint seed to form the independent outcome-check bank.
    """
    if not episodes:
        return []
    states = [prefix(ep, t) for ep, t in zip(episodes, turn_indices)]
    prompts = [build_prompt(s.q.question, s.turns) for s in states]
    sib_responses = policy.generate(prompts, n=K, temperature=temperature, seed=seed)

    jobs, owners = [], []  # one job per (fork, sibling, continuation)
    for f, (state, resps) in enumerate(zip(states, sib_responses)):
        for k, resp in enumerate(resps):
            for r in range(R + outcome_R):
                jobs.append((prefix(state, len(state.turns)), resp))
                owners.append((f, k, r))
    finished = run_episodes([j[0] for j in jobs], policy, env_factory, forced_first=[j[1] for j in jobs],
                            temperature=temperature, seed=seed + 1)

    grouped: Dict[tuple, List[Episode]] = {}
    for (f, k, _), done_ep in zip(owners, finished):  # owners are in r order within each (f, k)
        grouped.setdefault((f, k), []).append(done_ep)

    forks = []
    for f, (ep, t, state, prompt, resps) in enumerate(zip(episodes, turn_indices, states, prompts, sib_responses)):
        sibs = []
        for k, resp in enumerate(resps):
            conts = grouped.get((f, k), [])
            rewards = [float(c.reward or 0.0) for c in conts]
            action = conts[0].turns[len(state.turns)].action if conts else ""
            steps = sum(len(c.turns) - len(state.turns) for c in conts)
            answers = [final_answer(c) for c in conts]
            sibs.append(Sibling(response=resp, action=action, returns=rewards[:R], outcome_returns=rewards[R:],
                                env_steps=steps, answers=answers))
        forks.append(Fork(fork_id=f"{ep.q.qid}@{t}", qid=ep.q.qid, data_source=ep.q.data_source, turn_index=t,
                          state=state.to_dict(), prompt=prompt, siblings=sibs))
    return forks
