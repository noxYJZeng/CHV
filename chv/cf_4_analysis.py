"""Analysis for Amendment 4 of chv/CF_PLAN.md: 4a label recheck, 4b bounded signed-term stability pilot.

Both rules were fixed before either run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

GRPO_SEEDS = (17, 29, 43)
SUBSETS = ("train", "heldout")
DECISIVE_MIN = 0.2


def _boot(x: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def _summ(d: np.ndarray, n_boot: int, seed: int) -> Dict:
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    return {"n": int(len(d)), "mean": float(d.mean()), "ci": _boot(d, n_boot, seed),
            "share_answer": float(np.mean(d >= DECISIVE_MIN)), "share_search": float(np.mean(d <= -DECISIVE_MIN)),
            "share_tie": float(np.mean(np.abs(d) < DECISIVE_MIN))}


def relabel_report(rows: List[Dict], n_boot: int = 10_000, seed: int = 0) -> Dict:
    """``rows``: one per (policy, state) with keys qid, subset, data_source, policy ("pi0" | "grpo_s<seed>"),
    D_ans (= V_answer - V_search, F1) and natural_answer_share.

    Frozen outcome, per subset, on the grpo D_ans (per state the mean over the 3 seeds):
    retained = 95% CI lower bound > 0; vanished = point estimate <= 0; weakened = otherwise.
    Overall: retained only if both subsets are retained; vanished if either is vanished; else weakened."""
    rep = {}
    for sub in SUBSETS:
        rs = [r for r in rows if r["subset"] == sub]
        qids = sorted({r["qid"] for r in rs})
        D = {(r["policy"], r["qid"]): r["D_ans"] for r in rs}
        nat = {(r["policy"], r["qid"]): r["natural_answer_share"] for r in rs}
        pols = ["pi0"] + [f"grpo_s{s}" for s in GRPO_SEEDS]
        arr = {p: np.array([D.get((p, q), np.nan) for q in qids], float) for p in pols}
        with np.errstate(all="ignore"):
            arr["grpo"] = np.nanmean(np.stack([arr[f"grpo_s{s}"] for s in GRPO_SEEDS]), 0)
        r = {p: _summ(arr[p], n_boot, seed) for p in arr}
        for p in pols:
            r[p]["natural_answer_share"] = float(np.nanmean([nat.get((p, q), np.nan) for q in qids]))
        diff = arr["grpo"] - arr["pi0"]
        r["grpo-pi0"] = {k: v for k, v in _summ(diff, n_boot, seed).items() if not k.startswith("share")}
        r["by_source"] = {}
        srcs = {r_["qid"]: r_["data_source"] for r_ in rs}
        for s in sorted(set(srcs.values())):
            m = np.array([srcs[q] == s for q in qids])
            r["by_source"][s] = {"pi0": _summ(arr["pi0"][m], n_boot, seed), "grpo": _summ(arr["grpo"][m], n_boot, seed)}
        g = r["grpo"]
        r["outcome"] = ("retained" if g.get("n") and g["ci"][0] > 0 else
                        "vanished" if not g.get("n") or g["mean"] <= 0 else "weakened")
        rep[sub] = r
    outs = [rep[s]["outcome"] for s in SUBSETS]
    rep["decision"] = {"subsets": dict(zip(SUBSETS, outs)),
                       "outcome": "retained" if all(o == "retained" for o in outs)
                       else ("vanished" if "vanished" in outs else "weakened"),
                       "rule": "grpo D_ans (seed mean per state): CI lower > 0 -> retained; mean <= 0 -> vanished; "
                               "else weakened; overall retained only if both subsets are"}
    return rep


# ------------------------------------------------------------------------------------------- 4b pilot
VALID_DROP = 0.05
TURNS_RISE = 0.5
EM_DROP = 0.05
MAX_GRAD_RATIO = 1.0
MIN_COVERAGE = 0.95
MIN_SIGNAL_ROWS = 20


def _pooled(diags: List[Dict], g: str) -> Dict:
    n = sum(d[g]["n_signal"] for d in diags)
    al = sum(d[g]["n_signal"] * d[g]["aligned_share"] for d in diags if d[g]["n_signal"])
    rows = sum(d[g]["n"] for d in diags)
    return {"n_rows": rows, "n_signal": n, "aligned_share": al / n if n else float("nan"),
            "chose_guided_share": float(np.nansum([d[g]["n"] * d[g]["chose_guided_share"] for d in diags]) / rows)
            if rows else float("nan"),
            "abs_delta_dec_median_by_update": [d[g]["abs_delta_dec_median"] for d in diags],
            "abs_delta_other_mean_by_update": [d[g]["abs_delta_other_mean"] for d in diags],
            "aux_mass_dec_share_by_update": [d[g]["aux_mass_dec_share"] for d in diags]}


def pilot_report(log: List[Dict], arm: str) -> Dict:
    """``log``: the run's log.jsonl lines (updates 0..N-1, N >= 5, cf_diag = 1). ``arm`` in {cond, fixed}.

    Frozen stability rule, all must hold (4b: N = 5; 4c applies it to every 30-update run):
    S1 valid-action rate at every update >= 1 >= update-0 rate - 0.05;
    S2 mean turns at every update >= 1 <= update-0 turns + 0.5;
    S3 train EM, mean of the last 2 updates >= mean of updates 0-1 - 0.05;
    S4 median over updates of |grad aux| / |grad GRPO| (first minibatch, before clipping) <= 1;
    S5 the decision token is located in >= 95% of guided rows with a valid action;
    S6 at the decision token, delta is aligned with the guided type in > 50% of rows with |delta| > 1e-3, on
       every guided type the arm uses (cond: answer and search; fixed: search), with >= 20 such rows each."""
    log = sorted(log, key=lambda x: x["update"])
    u = {k: [x.get(k, float("nan")) for x in log] for k in ("valid_rate", "turns", "em", "f1", "kl", "grad_norm")}
    gs = [x["grad_split"] for x in log if "grad_split" in x]
    dg = [x["cf_diag"] for x in log if "cf_diag" in x]
    n_valid = sum(d["n_valid"] for d in dg)
    cov = sum(d["n_valid"] * d["coverage"] for d in dg if d["n_valid"]) / n_valid if n_valid else float("nan")
    types = ("answer", "search") if arm == "cond" else ("search",)
    pooled = {g: _pooled(dg, g) for g in ("answer", "search")}
    ratio = float(np.median([g["ratio"] for g in gs])) if gs else float("nan")
    checks = {
        "S1_valid": bool(len(log) >= 5 and min(u["valid_rate"][1:]) >= u["valid_rate"][0] - VALID_DROP),
        "S2_turns": bool(len(log) >= 5 and max(u["turns"][1:]) <= u["turns"][0] + TURNS_RISE),
        "S3_em": bool(len(log) >= 5 and np.mean(u["em"][-2:]) >= np.mean(u["em"][0:2]) - EM_DROP),
        "S4_grad": bool(np.isfinite(ratio) and ratio <= MAX_GRAD_RATIO),
        "S5_coverage": bool(np.isfinite(cov) and cov >= MIN_COVERAGE),
        "S6_direction": bool(all(pooled[g]["n_signal"] >= MIN_SIGNAL_ROWS and pooled[g]["aligned_share"] > 0.5
                                 for g in types)),
    }
    return {"arm": arm, "updates": len(log), "by_update": u,
            "grad_split": gs, "grad_ratio_median": ratio, "coverage": cov, "direction": pooled,
            "checks": checks, "stable": all(checks.values())}


def pilot_decision(reports: Dict[str, Dict]) -> Dict:
    return {"stable": {a: r["stable"] for a, r in reports.items()},
            "stability_passed": bool(reports) and all(r["stable"] for r in reports.values())}


def analyze_pilot_dir(runs: Dict[str, str]) -> Dict:
    reps = {a: pilot_report([json.loads(l) for l in Path(d, "log.jsonl").read_text().splitlines()], a)
            for a, d in runs.items()}
    return {"arms": reps, "decision": pilot_decision(reps)}


# ------------------------------------------------------------------------- 4c: decision-token probabilities
PROB_METRICS = ("p_answer", "p_search", "p_answer_rel", "logodds_answer")
PROB_COMPARISONS = (("cond", "fixed"), ("cond", "grpo"), ("fixed", "grpo"), ("grpo", "pi0"), ("cond", "pi0"),
                    ("fixed", "pi0"))


def prob_record(lp_search: float, lp_answer: float) -> Dict:
    ps, pa = float(np.exp(lp_search)), float(np.exp(lp_answer))
    return {"p_search": ps, "p_answer": pa, "p_answer_rel": pa / (pa + ps), "logodds_answer": lp_answer - lp_search}


def probs_report(probs: Dict[str, List[Dict]], n_boot: int = 10_000) -> Dict:
    """``probs[arm]`` = one dict per seed (pi0: one) with "heldout": rows {qid, decisive, label, p_*, logodds}.
    Reported, not gated: does training move the no-guidance probability of the answer tag at L0, even where
    the sampled action does not change yet."""
    from chv.cf_1b_analysis import SUBSETS, _matrix, compare

    subsets = ("answer", "search", "decisive", "near_tie")
    levels = {a: {f"{m}|{s}": float(_matrix(ev, "heldout", m, SUBSETS[s])[1].mean()) for m in PROB_METRICS
                  for s in subsets} for a, ev in probs.items()}
    comps = {f"{a}-{b}": {f"{m}|{s}": compare(probs[a], probs[b], m, s, n_boot) for m in ("p_answer_rel", "logodds_answer")
                          for s in subsets} for a, b in PROB_COMPARISONS if a in probs and b in probs}
    return {"levels": levels, "comparisons": comps,
            "definition": "L0 prompt + '<' (the start of 99.7% of pi_0's no-guidance L0 responses); next-token "
                          "probability of 'search' and 'answer'; p_answer_rel = p_answer / (p_answer + p_search)"}
