"""CHV writer reward: covariance between the skill-induced gate and sibling returns."""

from __future__ import annotations

from typing import Sequence

import numpy as np

GATE_BETA = 5.0  # SEED's default OPD gate sharpness (SEED_OPD_GATE_BETA)


def gate(delta: Sequence[float], beta: float = GATE_BETA) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-beta * np.asarray(delta, float)))


def fork_covariance(delta: Sequence[float], G: Sequence[float], beta: float = GATE_BETA) -> float:
    """Centered sample covariance over the K siblings of one fork (0 for constant gate or tied returns)."""
    w, g = gate(delta, beta), np.asarray(G, float)
    if len(g) < 2:
        return 0.0
    return float(np.sum((w - w.mean()) * (g - g.mean())) / (len(g) - 1))


def writer_reward(deltas: Sequence[Sequence[float]], Gs: Sequence[Sequence[float]], beta: float = GATE_BETA) -> float:
    """r(s) = mean over the target forks of Cov_k(sigma(beta * Delta_s), G)."""
    return float(np.mean([fork_covariance(d, g, beta) for d, g in zip(deltas, Gs)]))


def ha_reward(deltas: Sequence[Sequence[float]], Gs: Sequence[Sequence[float]]) -> float:
    """r(s) = mean over target forks with an unequal-return pair of (state HA - 0.5); 0 if there are none."""
    from chv.ha import state_pair_score

    scores = [sc - 0.5 for sc in (state_pair_score(d, g) for d, g in zip(deltas, Gs)) if sc is not None]
    return float(np.mean(scores)) if scores else 0.0


def group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """GRPO advantages among the M skills written for one source episode."""
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + eps)
