"""W0 of chv/WRITER_PLAN.md: can the frozen executor use local text guidance built directly from same-state
branch results (no writer)? Frozen before the run.

Per L1 state: K natural siblings, each with an A half (R continuations: selection) and a disjoint B half (R
continuations: D-act scoring). D-text = a fixed template built from the best A-half sibling. Executions (next
action sampled with the guidance inserted as SEED's teacher prompt, then continued without guidance) under: none,
D-text, a fixed generic text, shuffled D-text.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

GENERIC = ("Before acting, check whether the retrieved documents directly support an answer; if a needed fact is "
           "missing, search for that specific fact.")
TEMPLATE_SEARCH = 'In trials from this state, searching for "{q}" led to better results than the alternatives.'
TEMPLATE_ANSWER = ("In trials from this state, answering now from the retrieved evidence led to better results than "
                   "searching again.")
CONDITIONS = ("none", "dtext", "generic", "shuffled")
_SEARCH = re.compile(r"<search>(.*?)</search>", re.I | re.S)


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def query_of(action: str) -> Optional[str]:
    m = _SEARCH.search(action or "")
    return m.group(1).strip() if m else None


def sibling_type(action: str) -> str:
    a = (action or "").lstrip()
    return "search" if a.startswith("<search>") else ("answer" if a.startswith("<answer>") else "invalid")


def best_sibling(f1_A: Sequence[Sequence[float]], types: Sequence[str]) -> Optional[int]:
    """Index of the valid (search / answer) sibling with the highest A-half mean F1; ties -> lowest index."""
    best, val = None, -np.inf
    for k, (r, t) in enumerate(zip(f1_A, types)):
        if t == "invalid" or not len(r):
            continue
        m = float(np.mean(r))
        if m > val:
            best, val = k, m
    return best


def leaks(query: str, candidates: Sequence[str], visible: str) -> bool:
    """The query contains a gold alias or a post-fork answer string that is not already in the visible state."""
    q, v = f" {_norm(query)} ", f" {_norm(visible)} "
    for c in candidates:
        c = _norm(c)
        if len(c) >= 2 and f" {c} " in q and f" {c} " not in v:
            return True
    return False


def dtext(actions: Sequence[str], f1_A: Sequence[Sequence[float]], golds: Sequence[str], answers: Sequence[str],
          visible: str) -> Dict:
    """D-text of one state and how it was built. Leaking or unavailable -> the generic text (counted)."""
    types = [sibling_type(a) for a in actions]
    k = best_sibling(f1_A, types)
    if k is None:
        return {"text": GENERIC, "best": None, "best_type": None, "source": "no_valid_sibling"}
    if types[k] == "answer":
        return {"text": TEMPLATE_ANSWER, "best": k, "best_type": "answer", "source": "template"}
    q = query_of(actions[k]) or ""
    if not q or leaks(q, list(golds) + list(answers), visible):
        return {"text": GENERIC, "best": k, "best_type": "search", "source": "leak" if q else "empty_query"}
    return {"text": TEMPLATE_SEARCH.format(q=q), "best": k, "best_type": "search", "source": "template"}


def shuffle_within(texts: List[str], groups: List[str], seed: int) -> List[str]:
    """Each state gets the D-text of another state of the same group (a permutation followed by a cyclic shift)."""
    rng = np.random.default_rng(seed)
    out = list(texts)
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        if len(idx) < 2:
            continue
        perm = list(rng.permutation(idx))
        for a, b in zip(perm, perm[1:] + perm[:1]):
            out[a] = texts[b]
    return out


def _boot(d: np.ndarray, n_boot: int, seed: int = 0) -> Dict:
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": int(len(d))}


COMPARISONS = (("dtext", "none"), ("dtext", "generic"), ("dtext", "shuffled"), ("dact", "none"),
               ("generic", "none"), ("shuffled", "none"), ("dact", "dtext"))


def analyze(rows: List[Dict], n_boot: int = 10_000) -> Dict:
    """rows: one per state with keys data_source, best_type, dtext_source and, per metric m in (f1, em),
    m_<cond> = mean over executions (cond in CONDITIONS) and m_dact = mean B-half return of the best sibling."""
    rep = {}
    subsets = {"all": lambda r: True, "best_search": lambda r: r["best_type"] == "search",
               "best_answer": lambda r: r["best_type"] == "answer",
               **{s: (lambda s: lambda r: r["data_source"] == s)(s) for s in sorted({r["data_source"] for r in rows})}}
    for m in ("f1", "em"):
        rep[m] = {"levels": {c: float(np.nanmean([r[f"{m}_{c}"] for r in rows])) for c in CONDITIONS + ("dact",)},
                  "comparisons": {}}
        for a, b in COMPARISONS:
            rep[m]["comparisons"][f"{a}-{b}"] = {
                s: _boot(np.array([r[f"{m}_{a}"] - r[f"{m}_{b}"] for r in rows if keep(r)], float), n_boot)
                for s, keep in subsets.items()}
    c = rep["f1"]["comparisons"]
    g1, g2 = c["dtext-none"]["all"], c["dtext-generic"]["all"]
    passed = g1["ci95"][0] > 0 and g2["ci95"][0] > 0
    rep["decision"] = {
        "W0_passed": bool(passed), "dtext-none": g1, "dtext-generic": g2,
        "rule": "F1 executed gain over all predefined L1 states: D-text - none and D-text - generic, both 95% CI "
                "lower bound > 0",
        "reading": ("the executor can use concrete action guidance built from the branch results (D-text contains "
                    "the best query); this does not yet show it can use abstract skills") if passed else
                   "W0 not passed: stop before writer training"}
    rep["n_states"] = len(rows)
    rep["dtext_sources"] = {k: sum(r["dtext_source"] == k for r in rows) for k in
                            ("template", "leak", "empty_query", "no_valid_sibling")}
    rep["best_type"] = {k: sum(r["best_type"] == k for r in rows) for k in ("search", "answer", None)}
    return rep
