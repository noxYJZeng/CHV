"""Frozen analysis of step 1b (chv/CF_PLAN.md).

Arms (3 seeds each, 17 / 29 / 43): grpo, fixed (signed term, lambda*, fixed search text), cond (signed term,
lambda*, the state's label text; main arm), gated (Group-1 gated OPD, coefficient 0.01, label text). pi0 = the
untrained start, evaluated once.

Held-out L0 states (cf_l0_confirm, A-half labels): per state, the seed-mean of each arm. Differences are
bootstrapped over states (one state per question), B = 10,000; per-seed differences pair equal seeds.

Primary mechanism comparison: cond - fixed, match rate (natural next action = label) on the answer-labelled
decisive states. Frozen rule to expand to a writer trial: its 95% CI lower bound > 0, all 3 seed differences
> 0, and the cond - fixed match rate over all decisive states > 0 (point estimate; guards against trading the
search-labelled states). Everything else is reported, not gated; a mechanism result is not a task gain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

ARMS = ("grpo", "fixed", "cond", "gated")
SEEDS = (17, 29, 43)
SUBSETS: Dict[str, Callable[[Dict], bool]] = {
    "decisive": lambda r: r["decisive"],
    "answer": lambda r: r["decisive"] and r["label"] == "answer",
    "search": lambda r: r["decisive"] and r["label"] == "search",
    "near_tie": lambda r: not r["decisive"],
}
METRICS = ("match", "search_share", "f1", "em")
COMPARISONS = (("cond", "fixed"), ("cond", "grpo"), ("fixed", "grpo"), ("cond", "gated"), ("gated", "grpo"),
               ("grpo", "pi0"), ("fixed", "pi0"), ("cond", "pi0"), ("gated", "pi0"))


def _matrix(evals: List[Dict], part: str, metric: str, keep: Callable[[Dict], bool]) -> (List[str], np.ndarray):
    rows = [r for r in evals[0][part] if keep(r)]
    qids = [r["qid"] for r in rows]
    cols = []
    for ev in evals:
        by = {r["qid"]: r for r in ev[part]}
        cols.append([by[q][metric] for q in qids])
    return qids, np.array(cols, float).T  # states x seeds


def compare(a: List[Dict], b: List[Dict], metric: str, subset: str, n_boot: int = 10_000, seed: int = 0) -> Dict:
    keep = SUBSETS[subset]
    if metric == "match" and subset == "near_tie":
        return {"n_states": 0}
    _, A = _matrix(a, "heldout", metric, keep)
    _, B = _matrix(b, "heldout", metric, keep)
    if not len(A):
        return {"n_states": 0}
    d = A.mean(1) - B.mean(1)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    per_seed = [float(A[:, k].mean() - B[:, k].mean()) for k in range(A.shape[1])] if A.shape[1] == B.shape[1] else []
    return {"diff": float(d.mean()), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "a": float(A.mean()), "b": float(B.mean()), "per_seed": per_seed, "n_states": int(len(d))}


def compare_dev(a: List[Dict], b: List[Dict], metric: str, n_boot: int = 10_000, seed: int = 0) -> Dict:
    """Macro over NQ / HotpotQA of the seed-mean per-question difference; resampling within source."""
    rng = np.random.default_rng(seed)
    point, boots, per_src = [], [], {}
    for src in ("nq", "hotpotqa"):
        _, A = _matrix(a, "dev", metric, lambda r, s=src: r["data_source"] == s)
        _, B = _matrix(b, "dev", metric, lambda r, s=src: r["data_source"] == s)
        d = A.mean(1) - B.mean(1)
        per_src[src] = {"a": float(A.mean()), "b": float(B.mean()), "diff": float(d.mean())}
        point.append(d.mean())
        boots.append(d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1))
    boot = np.mean(boots, axis=0)
    return {"diff": float(np.mean(point)), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "per_source": per_src}


def decision(primary: Dict, decisive_match: Dict) -> Dict:
    ok_ci = bool(primary.get("n_states") and primary["ci95"][0] > 0)
    ok_seeds = bool(primary.get("per_seed") and all(x > 0 for x in primary["per_seed"]))
    ok_guard = bool(decisive_match.get("n_states") and decisive_match["diff"] > 0)
    return {"primary": "cond - fixed, match rate, answer-labelled held-out states",
            "ci_lower_positive": ok_ci, "all_seeds_positive": ok_seeds, "decisive_match_positive": ok_guard,
            "expand_to_writer_trial": ok_ci and ok_seeds and ok_guard}


def analyze(evals: Dict[str, List[Dict]], n_boot: int = 10_000) -> Dict:
    held = {f"{a}-{b}": {f"{m}|{s}": compare(evals[a], evals[b], m, s, n_boot) for m in METRICS for s in SUBSETS}
            for a, b in COMPARISONS if a in evals and b in evals}
    dev = {f"{a}-{b}": {m: compare_dev(evals[a], evals[b], m, n_boot) for m in ("em", "f1")}
           for a, b in COMPARISONS if a in evals and b in evals}
    levels = {arm: {f"{m}|{s}": float(_matrix(ev, "heldout", m, SUBSETS[s])[1].mean())
                    for m in METRICS for s in SUBSETS if not (m == "match" and s == "near_tie")}
              for arm, ev in evals.items()}
    out = {"levels": levels, "heldout": held, "dev": dev}
    if "cond-fixed" in held:
        out["decision"] = decision(held["cond-fixed"]["match|answer"], held["cond-fixed"]["match|decisive"])
    return out


def analyze_dir(d: str) -> Dict:
    p = Path(d)
    evals = {arm: [json.loads((p / f"{arm}_s{s}.json").read_text()) for s in SEEDS] for arm in ARMS
             if all((p / f"{arm}_s{s}.json").exists() for s in SEEDS)}
    if (p / "pi0.json").exists():
        evals["pi0"] = [json.loads((p / "pi0.json").read_text())]
    rep = analyze(evals)
    rep["arms_present"] = sorted(evals)
    return rep
