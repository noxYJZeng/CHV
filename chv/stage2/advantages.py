"""Advantages for Stage 2.

Main rows: SEED's ``mean_std_norm`` episode-level GRPO advantage, broadcast to every turn of the
episode (SEED_STEP_ADV_W = 0 in SEED's search recipe). Episode score = EM minus SEED's invalid-action
penalty (0.01 per invalid turn).

Branch rows (branch_adv): at one fork state, sibling k's advantage is its return minus the mean of
the other siblings' returns (leave-one-out baseline, as in BPO), scaled by the siblings' return std
so that it lives on the same scale as the normalized episode advantages.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, List, Sequence

import numpy as np

INVALID_ACTION_PENALTY = 0.01
EPS = 1e-6


def episode_score(reward: float, n_invalid: int, penalty: float = INVALID_ACTION_PENALTY) -> float:
    return float(reward) - penalty * n_invalid


def grpo_advantages(scores: Sequence[float], groups: Sequence[Hashable], eps: float = EPS) -> np.ndarray:
    scores = np.asarray(scores, float)
    adv = np.zeros_like(scores)
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    for members in idx.values():
        s = scores[members]
        adv[members] = (s - s.mean()) / (s.std(ddof=1) + eps) if len(s) > 1 else 0.0
    return adv


def loo_branch_advantages(returns: Sequence[float], eps: float = EPS) -> np.ndarray:
    g = np.asarray(returns, float)
    K = len(g)
    if K < 2:
        return np.zeros(K)
    loo = g - (g.sum() - g) / (K - 1)
    return loo / (g.std(ddof=1) + eps)
