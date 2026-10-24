"""Analysis for Amendment 6 of chv/CF_PLAN.md: routing vs execution diagnosis (fixed before the run).

R(e, r) = mean over states of p_r(s) V_e(answer, s) + (1 - p_r(s)) V_e(search, s), on the 1,000 cf_l0_confirm
held-out states, with stratum weights 47 / 371 / 582 (each stratum's mean over its measured states).
Paired, stratified bootstrap over states, B = 10,000.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

STRATA = ("answer", "search", "near_tie")
POP = {"answer": 47, "search": 371, "near_tie": 582}
EXECUTORS = ("grpo", "dc", "df")
ROUTERS = ("grpo", "dc", "df", "label", "always_search", "always_answer", "dc_greedy", "df_greedy", "grpo_greedy")


def values(rows: List[Dict], metric: str = "f1") -> Dict[str, Dict[str, Dict[str, float]]]:
    """rows: one per (executor, state) with keys executor, qid, V_answer/V_search (F1) and EM_answer/EM_search."""
    key = {"f1": ("V_answer", "V_search"), "em": ("EM_answer", "EM_search")}[metric]
    out: Dict = {}
    for r in rows:
        out.setdefault(r["executor"], {})[r["qid"]] = {"answer": r[key[0]], "search": r[key[1]]}
    return out


def routers(probs: Dict[str, Dict[str, float]], strata: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """probs[name][qid] = p_answer_rel at the decision token (name in grpo, dc, df). Returns p(answer) per router."""
    out = {n: dict(p) for n, p in probs.items()}
    for n, p in probs.items():
        out[f"{n}_greedy"] = {q: float(x > 0.5) for q, x in p.items()}
    out["label"] = {q: float(s == "answer") for q, s in strata.items()}
    out["always_search"] = {q: 0.0 for q in strata}
    out["always_answer"] = {q: 1.0 for q in strata}
    return out


def _state_matrix(V, P, strata, pairs):
    """Per stratum: the qids with finite V for every executor, and a states x len(pairs) matrix of the per-state
    route value p V_a + (1 - p) V_s."""
    out = {}
    for k in STRATA:
        qs = sorted(q for q, s in strata.items() if s == k and all(
            np.isfinite(V[e][q]["answer"]) and np.isfinite(V[e][q]["search"]) for e in V))
        M = np.array([[P[r][q] * V[e][q]["answer"] + (1 - P[r][q]) * V[e][q]["search"] for e, r in pairs]
                      for q in qs], float).reshape(len(qs), len(pairs))
        out[k] = (qs, M)
    return out


def _weighted(means: Dict[str, np.ndarray]) -> np.ndarray:
    tot = sum(POP.values())
    return sum(POP[k] / tot * means[k] for k in STRATA)


def contrast(V, P, strata, plus, minus, n_boot: int = 10_000, seed: int = 0) -> Dict:
    """Difference of R(plus) - R(minus), plus/minus = (executor, router); per stratum and weighted."""
    mats = _state_matrix(V, P, strata, [plus, minus])
    rng = np.random.default_rng(seed)
    out, point, boots = {}, {}, {}
    for k in STRATA:
        _, M = mats[k]
        d = M[:, 0] - M[:, 1]
        point[k] = float(d.mean())
        boots[k] = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
        out[k] = {"diff": point[k], "ci95": [float(x) for x in np.percentile(boots[k], [2.5, 97.5])], "n": int(len(d))}
    wb = _weighted(boots)
    out["weighted"] = {"diff": float(_weighted(point)), "ci95": [float(x) for x in np.percentile(wb, [2.5, 97.5])]}
    return out


def levels(V, P, strata) -> Dict:
    pairs = [(e, r) for e in EXECUTORS for r in ROUTERS]
    mats = _state_matrix(V, P, strata, pairs)
    out = {}
    for j, (e, r) in enumerate(pairs):
        m = {k: float(mats[k][1][:, j].mean()) for k in STRATA}
        out[f"{e}|{r}"] = {**m, "weighted": float(_weighted(m))}
    return out


def executor_by_type(V, strata, a: str, b: str, n_boot: int = 10_000, seed: int = 0) -> Dict:
    """V_a(t, s) - V_b(t, s) per action type and stratum (bootstrap over states)."""
    rng = np.random.default_rng(seed)
    out = {}
    for t in ("answer", "search"):
        for k in STRATA:
            d = np.array([V[a][q][t] - V[b][q][t] for q, s in strata.items() if s == k
                          and np.isfinite(V[a][q][t]) and np.isfinite(V[b][q][t])], float)
            b_ = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
            out[f"{t}|{k}"] = {"diff": float(d.mean()), "ci95": [float(x) for x in np.percentile(b_, [2.5, 97.5])],
                               "n": int(len(d))}
    return out


def reading(route: Dict, exe: Dict) -> Dict:
    r, e = route["weighted"], exe["weighted"]
    rl = "positive" if r["ci95"][0] > 0 else ("not_positive" if r["diff"] <= 0 else "unclear")
    el = "damaged" if e["ci95"][1] < 0 else ("not_damaged" if e["diff"] >= 0 else "unclear")
    if rl == "positive" and el == "damaged":
        txt = "decision training probably damaged content generation"
    elif rl == "not_positive":
        txt = "state selection not accurate enough"
    else:
        txt = "other combination: reported as is"
    return {"ROUTE": rl, "EXEC": el, "reading": txt,
            "rule": "ROUTE = R(grpo,dc) - R(grpo,df): CI lower > 0 positive, point <= 0 not positive; "
                    "EXEC = R(dc,dc) - R(df,dc): CI upper < 0 damaged, point >= 0 not damaged (weighted, F1)"}


CONTRASTS = {
    "ROUTE": (("grpo", "dc"), ("grpo", "df")),
    "EXEC": (("dc", "dc"), ("df", "dc")),
    "self_dc-df": (("dc", "dc"), ("df", "df")),
    "route_dc-grpo|grpo": (("grpo", "dc"), ("grpo", "grpo")),
    "route_df-grpo|grpo": (("grpo", "df"), ("grpo", "grpo")),
    "route_label-df|grpo": (("grpo", "label"), ("grpo", "df")),
    "route_dc_greedy-df|grpo": (("grpo", "dc_greedy"), ("grpo", "df")),
    "exec_dc-grpo|dc": (("dc", "dc"), ("grpo", "dc")),
    "exec_df-grpo|df": (("df", "df"), ("grpo", "df")),
    "exec_dc-df|df": (("dc", "df"), ("df", "df")),
    "self_dc-grpo": (("dc", "dc"), ("grpo", "grpo")),
    "self_df-grpo": (("df", "df"), ("grpo", "grpo")),
}


def analyze6(rows: List[Dict], probs: Dict[str, Dict[str, float]], strata: Dict[str, str],
             observed: Dict[str, Dict[str, float]] = None, n_boot: int = 10_000) -> Dict:
    """observed[executor][qid] = held-out F1 of that Actor's own Amendment 5 / 1b evaluation (sanity check)."""
    P = routers(probs, strata)
    rep = {}
    for metric in ("f1", "em"):
        V = values(rows, metric)
        rep[metric] = {"levels": levels(V, P, strata),
                       "contrasts": {n: contrast(V, P, strata, a, b, n_boot) for n, (a, b) in CONTRASTS.items()},
                       "executor_by_type": {f"{a}-{b}": executor_by_type(V, strata, a, b, n_boot)
                                            for a, b in (("dc", "df"), ("dc", "grpo"), ("df", "grpo"))}}
    rep["decision"] = reading(rep["f1"]["contrasts"]["ROUTE"], rep["f1"]["contrasts"]["EXEC"])
    if observed:
        lv = rep["f1"]["levels"]
        rep["self_consistency"] = {e: {k: {"predicted": lv[f"{e}|{e}"][k], "observed": float(np.mean(
            [observed[e][q] for q, s in strata.items() if s == k]))} for k in STRATA} for e in observed}
    rep["n_states"] = {k: sum(s == k for s in strata.values()) for k in STRATA}
    return rep
