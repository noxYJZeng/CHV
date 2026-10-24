"""Amendment 7 of chv/CF_PLAN.md: a cost-sensitive answer/search router in front of the frozen grpo_s17 executor.

D(h) = V(answer, h) - V(search, h), measured with the frozen executor (type-forced, F1). The router is a linear
head on frozen executor features; it is trained with the weighted logistic loss (label 1[D > 0], weight |D|), so
a wrong choice costs in proportion to |D|. Gain of a router over always-search on a set of states:
G = mean over states of 1[route = answer] * D(h).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
TAUS = tuple(round(0.05 * k, 2) for k in range(1, 20))
FOLDS = 5
CV_SEED = 7007


def standardize(X: np.ndarray, mu: np.ndarray = None, sd: np.ndarray = None):
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-6
    return (X - mu) / sd, mu, sd


def fit_logistic(X: np.ndarray, D: np.ndarray, lam: float, iters: int = 200) -> np.ndarray:
    """Weighted logistic regression, label 1[D > 0], weight |D| (normalised), L2 = lam * |beta|^2.
    Returns [beta, bias]."""
    import torch

    x = torch.tensor(X, dtype=torch.float64)
    y = torch.tensor((D > 0).astype(float), dtype=torch.float64)
    w = torch.tensor(np.abs(D) / max(np.abs(D).sum(), 1e-12), dtype=torch.float64)
    theta = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = x @ theta[:-1] + theta[-1]
        loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() \
            + lam * (theta[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return theta.detach().numpy()


def scores(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(X @ theta[:-1] + theta[-1])))


def weighted_logloss(p: np.ndarray, D: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    y = D > 0
    return float((np.abs(D) * -np.where(y, np.log(p), np.log(1 - p))).sum() / max(np.abs(D).sum(), 1e-12))


def cv_select(feats: Dict[str, np.ndarray], D: np.ndarray, lambdas: Sequence[float] = LAMBDAS,
              folds: int = FOLDS, seed: int = CV_SEED) -> Dict:
    """5-fold CV over the router-training states; criterion = held-out weighted log-loss. Picks (layer, lambda).
    Also returns the out-of-fold scores of the chosen configuration."""
    n = len(D)
    fold = np.random.default_rng(seed).permutation(n) % folds
    table, oof = {}, {}
    for layer, X in feats.items():
        for lam in lambdas:
            p = np.zeros(n)
            for k in range(folds):
                tr, te = fold != k, fold == k
                Xtr, mu, sd = standardize(X[tr])
                th = fit_logistic(Xtr, D[tr], lam)
                p[te] = scores(th, standardize(X[te], mu, sd)[0])
            table[f"{layer}|{lam}"] = weighted_logloss(p, D)
            oof[f"{layer}|{lam}"] = p
    best = min(table, key=table.get)
    return {"cv_logloss": table, "best": best, "layer": best.split("|")[0], "lambda": float(best.split("|")[1]),
            "oof_scores": oof[best]}


def gain(route_answer: np.ndarray, D: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """Mean of 1[answer] * D (w: optional per-state weights summing to 1)."""
    v = route_answer.astype(float) * D
    return float(v.mean() if w is None else (w * v).sum())


def choose_tau(p: np.ndarray, D: np.ndarray, taus: Sequence[float] = TAUS) -> Dict:
    """tau maximising the calibration gain; ties -> the larger tau (fewer answers). If no tau has gain > 0,
    tau = None (always search)."""
    g = {t: gain(p > t, D) for t in taus}
    best = max(g.values())
    tau = max(t for t in taus if g[t] == best) if best > 0 else None
    return {"tau": tau, "gain_by_tau": {str(t): v for t, v in g.items()}, "best_gain": best}


def route(p: np.ndarray, tau: Optional[float]) -> np.ndarray:
    return np.zeros(len(p), bool) if tau is None else p > tau


def boot_gain(route_answer: np.ndarray, D: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> Dict:
    v = route_answer.astype(float) * D
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return {"gain": float(v.mean()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": int(len(v)),
            "answer_share": float(route_answer.mean())}


def boot_gain_strat(route_answer: np.ndarray, D: np.ndarray, strata: np.ndarray, pop: Dict[str, int],
                    n_boot: int = 10_000, seed: int = 0) -> Dict:
    """Stratified version (the Amendment 6 held-out sample, reweighted to the 1,000 states)."""
    rng = np.random.default_rng(seed)
    tot = sum(pop.values())
    point, boots = 0.0, np.zeros(n_boot)
    for k, n in pop.items():
        m = strata == k
        v = route_answer[m].astype(float) * D[m]
        point += n / tot * v.mean()
        boots += n / tot * v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    return {"gain": float(point), "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "answer_share": float(sum(pop[k] / tot * route_answer[strata == k].mean() for k in pop))}


def split_half_router(reps_answer: List[List[float]], reps_search: List[List[float]]):
    """Reference router that uses outcome labels: route by the first-half D, evaluate with the second-half D."""
    da, db = [], []
    for a, s in zip(reps_answer, reps_search):
        ha, hs = len(a) // 2, len(s) // 2
        da.append(np.mean(a[:ha]) - np.mean(s[:hs]) if ha and hs else np.nan)
        db.append(np.mean(a[ha:]) - np.mean(s[hs:]) if len(a) - ha and len(s) - hs else np.nan)
    return np.array(da), np.array(db)


def decision(confirm: Dict) -> Dict:
    g = confirm["gain"]
    est = g["ci95"][0] > 0
    return {"positive_gain_established": bool(est),
            "wording": ("a router learned with the frozen executor showed a positive net gain over always-search"
                        if est else ("no net gain was shown (point estimate > 0, CI includes 0)" if g["gain"] > 0
                                     else "no net gain was shown (point estimate <= 0)")),
            "next": "platform for the writer-skill test" if est else "end the L0 search/answer branch",
            "rule": "confirm gain over always-search (F1), 95% CI lower bound > 0"}
