import numpy as np
import pytest

from chv.ha import (_ha_vectorized, bootstrap_delta_ha, choose_R, decide, hindsight_alignment, split_half_agreement,
                    state_pair_score)
from chv.reward import fork_covariance, group_advantages, writer_reward


def test_pair_score_hand_example():
    # G: a > b = c ; delta orders a > b, ties b, c irrelevant (tied G)
    assert state_pair_score([0.3, 0.1, 0.2], [1.0, 0.0, 0.0]) == 1.0
    assert state_pair_score([0.1, 0.3, 0.2], [1.0, 0.0, 0.0]) == 0.0
    assert state_pair_score([0.1, 0.1, 0.0], [1.0, 0.0, 0.0]) == 0.75  # one tie (0.5), one correct (1)
    assert state_pair_score([0.1, 0.2], [0.5, 0.5]) is None


def test_ha_skips_all_tied_states():
    res = hindsight_alignment([[1, 0], [0, 1]], [[1, 0], [0.5, 0.5]])
    assert res.ha == 1.0 and res.n_eligible == 1 and res.eligible_fraction == 0.5


def test_vectorized_matches_loop():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(50, 8))
    G = rng.integers(0, 3, size=(50, 8)) / 2
    assert _ha_vectorized(d, G, 1e-6) == pytest.approx(hindsight_alignment(d, G).ha)


def test_split_half_perfect_and_choose_R():
    # deterministic returns: sibling k always gets k/K -> perfect agreement
    mats = [np.tile(np.arange(4)[:, None] / 4, (1, 32)) for _ in range(10)]
    rng = np.random.default_rng(0)
    assert split_half_agreement(mats, 4, rng)["agreement"] == 1.0
    assert choose_R(mats)["R"] == 4


def test_bootstrap_identical_writers_zero_and_decision():
    rng = np.random.default_rng(1)
    S, K, R = 40, 8, 8
    returns = rng.integers(0, 2, size=(S, K, R)).astype(float)
    G = returns.mean(2)
    good = G + rng.normal(scale=0.05, size=G.shape)  # well aligned
    noise = rng.normal(size=G.shape)
    strata = ["nq"] * 20 + ["hotpotqa"] * 20
    same = bootstrap_delta_ha(returns, {"a": noise, "b": noise, "base": noise}, strata, ["a", "b"], "base", B=200)
    assert same["delta_ha"] == 0.0
    better = bootstrap_delta_ha(returns, {"s17": good, "s29": good, "s43": good, "sft": noise}, strata,
                                ["s17", "s29", "s43"], "sft", B=300)
    assert better["delta_ha"] > 0.08
    assert decide(better, reliability_ok=True) == "supported"


def test_reward_properties():
    assert fork_covariance([0.2, 0.2, 0.2, 0.2], [1, 0, 1, 0]) == 0.0  # constant gate
    assert fork_covariance([0.3, -0.1, 0.2, 0.0], [0.5, 0.5, 0.5, 0.5]) == 0.0  # tied returns
    assert fork_covariance([1, -1, 1, -1], [1, 0, 1, 0]) > 0
    assert fork_covariance([-1, 1, -1, 1], [1, 0, 1, 0]) < 0
    assert writer_reward([[1, -1], [0, 0]], [[1, 0], [1, 0]]) == pytest.approx(fork_covariance([1, -1], [1, 0]) / 2)
    adv = group_advantages([0.1, 0.2, 0.3, 0.4])
    assert abs(adv.mean()) < 1e-9 and adv[3] > 0 > adv[0]
