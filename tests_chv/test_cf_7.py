import numpy as np

from chv.cf_7_route import (boot_gain, boot_gain_strat, choose_tau, cv_select, decision, fit_logistic, gain, route,
                            scores, split_half_router, standardize)


def _data(n=400, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    D = 0.5 * np.tanh(2 * X[:, 0]) - 0.15 + 0.05 * rng.normal(size=n)  # answer is better when x0 is large
    return X, D


def test_weighted_logistic_learns_cost_sensitive_rule():
    X, D = _data()
    Xs, mu, sd = standardize(X)
    th = fit_logistic(Xs, D, 1e-3)
    p = scores(th, Xs)
    assert gain(p > 0.5, D) > 0.5 * gain(D > 0, D) > 0
    assert gain(np.ones(len(D), bool), D) < gain(p > 0.5, D)


def test_cv_select_prefers_informative_layer():
    X, D = _data()
    noise = np.random.default_rng(1).normal(size=X.shape)
    cv = cv_select({"good": X, "noise": noise}, D, lambdas=(1e-3, 1e-1), folds=3)
    assert cv["layer"] == "good" and len(cv["oof_scores"]) == len(D)


def test_choose_tau_and_always_search_fallback():
    D = np.array([0.5, -0.4, -0.4, 0.2])
    p = np.array([0.9, 0.6, 0.4, 0.7])
    t = choose_tau(p, D, taus=(0.3, 0.5, 0.65, 0.8))
    assert t["tau"] == 0.65 and np.isclose(t["best_gain"], (0.5 + 0.2) / 4)
    assert choose_tau(p, -np.abs(D), taus=(0.3, 0.5))["tau"] is None
    assert not route(p, None).any()


def test_boot_and_decision():
    D = np.full(200, 0.05)
    g = boot_gain(np.ones(200, bool), D, n_boot=200)
    assert decision({"gain": g})["positive_gain_established"] is True
    neg = boot_gain(np.ones(200, bool), -D, n_boot=200)
    assert decision({"gain": neg})["next"] == "end the L0 search/answer branch"


def test_stratified_gain_and_split_half():
    D = np.array([1.0, 1.0, -1.0, -1.0])
    st = np.array(["answer", "answer", "search", "search"])
    g = boot_gain_strat(st == "answer", D, st, {"answer": 1, "search": 3}, n_boot=50)
    assert np.isclose(g["gain"], 0.25)
    da, db = split_half_router([[1, 1, 0, 0]], [[0, 0, 1, 1]])
    assert da[0] == 1 and db[0] == -1
