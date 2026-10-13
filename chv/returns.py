"""Return definitions for fork banks.

``em`` is the preregistered return: SEED's exact-match reward (stored in ``Sibling.returns``).
``f1`` is a candidate amendment: token F1 between each continuation's final answer and the gold
answers (max over golds), with the same answer normalization as SEED/Search-R1 EM. It is computed
from ``Sibling.answers``, so the same banks serve both definitions.
"""

from __future__ import annotations

from collections import Counter
from typing import List, Sequence

import numpy as np

from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.utils import normalize_answer

RETURN_KINDS = ("em", "f1")


def f1_score(prediction: str, golds: Sequence[str]) -> float:
    pred = normalize_answer(prediction).split()
    best = 0.0
    for g in golds:
        gold = normalize_answer(g).split()
        common = sum((Counter(pred) & Counter(gold)).values())
        if common == 0 or not pred or not gold:
            continue
        p, r = common / len(pred), common / len(gold)
        best = max(best, 2 * p * r / (p + r))
    return best


def returns_matrix(fork, kind: str = "em") -> np.ndarray:
    """K x R matrix of continuation returns for one fork (R = number of non-outcome continuations)."""
    if kind == "em":
        return fork.returns_matrix()
    if kind != "f1":
        raise ValueError(f"unknown return kind {kind}")
    golds: List[str] = list(fork.state["q"]["ground_truth"]["target"])
    rows = []
    for s in fork.siblings:
        if len(s.answers) < len(s.returns):
            raise ValueError(f"{fork.fork_id}: bank has no stored answers (built before answers were kept)")
        rows.append([f1_score(a, golds) for a in s.answers[:len(s.returns)]])
    return np.asarray(rows, float)
