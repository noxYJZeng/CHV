"""Amendment 5 of chv/CF_PLAN.md: fit check of supervision at the L0 decision position (seed 17, 30 updates).

Arms: distill_correct (frozen pi_0 + the state's label guidance as teacher), distill_fixed (frozen pi_0 + the search
guidance), label (one-hot label tag). The student always reads the plain context. Training-state fit decides whether
the optimisation channel works ("channel_established"); held-out results are reported for one seed, not gated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

ARMS5 = ("distill_correct", "distill_fixed", "label")
FIT_TEACHER_SHARE = 0.5  # final p_answer_rel on answer-labelled train states >= 0.5 x teacher's (label: >= 0.5)
FIT_VS_FIXED = 0.2  # ... and >= distill_fixed's + 0.2
FIT_SEARCH_MAX = 0.1  # final p_answer_rel on search-labelled train states <= 0.1


def fit_report(logs: Dict[str, List[Dict]], finals: Dict[str, Dict], teacher: Dict[str, Dict]) -> Dict:
    """``logs[arm]`` = log.jsonl lines (each with dp_fit = the state before that update); ``finals[arm]`` =
    dp_fit_final.json; ``teacher[arm]`` = dp_teacher.json (distill arms). Frozen rule, per arm except distill_fixed:
    F1 final answer-state p_answer_rel >= 0.5 x teacher's (label arm: >= 0.5);
    F2 final answer-state p_answer_rel >= distill_fixed's + 0.2;
    F3 final search-state p_answer_rel <= 0.1;
    F4 S1-S3 of chv.cf_4_analysis over all updates.
    channel_established = F1-F4."""
    from chv.cf_4_analysis import EM_DROP, TURNS_RISE, VALID_DROP

    out = {}
    fixed_final = finals["distill_fixed"]["answer"]["p_answer_rel"] if "distill_fixed" in finals else float("nan")
    for arm, log in logs.items():
        log = sorted(log, key=lambda x: x["update"])
        u = {k: [x[k] for x in log] for k in ("valid_rate", "turns", "em", "kl", "grad_norm", "dp_loss")}
        traj = {t: [x["dp_fit"][t]["p_answer_rel"] for x in log] + [finals[arm][t]["p_answer_rel"]]
                for t in ("answer", "search")}
        gs = [x["grad_split"]["ratio"] for x in log if "grad_split" in x]
        s1 = min(u["valid_rate"][1:]) >= u["valid_rate"][0] - VALID_DROP
        s2 = max(u["turns"][1:]) <= u["turns"][0] + TURNS_RISE
        s3 = np.mean(u["em"][-2:]) >= np.mean(u["em"][:2]) - EM_DROP
        fa, fs = finals[arm]["answer"]["p_answer_rel"], finals[arm]["search"]["p_answer_rel"]
        t_ans = teacher.get(arm, {}).get("answer", {}).get("p_answer_rel", 1.0 if arm == "label" else float("nan"))
        checks = {"S1_valid": bool(s1), "S2_turns": bool(s2), "S3_em": bool(s3)}
        if arm != "distill_fixed":
            checks.update(F1_teacher=bool(fa >= FIT_TEACHER_SHARE * t_ans),
                          F2_vs_fixed=bool(fa >= fixed_final + FIT_VS_FIXED),
                          F3_search_low=bool(fs <= FIT_SEARCH_MAX))
        out[arm] = {"by_update": u, "p_answer_rel": traj, "final": {k: v for k, v in finals[arm].items() if k != "states"},
                    "teacher": teacher.get(arm), "grad_ratio_median": float(np.median(gs)) if gs else float("nan"),
                    "grad_ratio": gs, "checks": checks,
                    "channel_established": None if arm == "distill_fixed" else all(checks.values())}
    return out


def heldout_report(evals: Dict[str, Dict], probs: Dict[str, Dict], n_boot: int = 10_000) -> Dict:
    """One seed per arm, bootstrap over states; ``evals``/``probs`` keyed by arm (plus references grpo, cond4c,
    fixed4c, pi0). Reported, not gated."""
    from chv.cf_1b_analysis import METRICS, SUBSETS, _matrix, compare, compare_dev
    from chv.cf_4_analysis import probs_report

    pairs = [("distill_correct", "distill_fixed"), ("label", "distill_fixed"), ("distill_correct", "label"),
             ("distill_correct", "grpo"), ("distill_fixed", "grpo"), ("label", "grpo"), ("distill_correct", "cond4c"),
             ("distill_correct", "pi0")]
    E = {a: [e] for a, e in evals.items()}
    held = {f"{a}-{b}": {f"{m}|{s}": compare(E[a], E[b], m, s, n_boot) for m in METRICS for s in SUBSETS}
            for a, b in pairs if a in E and b in E}
    dev = {f"{a}-{b}": {m: compare_dev(E[a], E[b], m, n_boot) for m in ("em", "f1")} for a, b in pairs if a in E and b in E}
    levels = {a: {f"{m}|{s}": float(_matrix(ev, "heldout", m, SUBSETS[s])[1].mean()) for m in METRICS for s in SUBSETS
                  if not (m == "match" and s == "near_tie")} for a, ev in E.items()}
    for a, e in evals.items():
        levels[a]["dev_em"] = float(np.mean([r["em"] for r in e["dev"]]))
        levels[a]["dev_f1"] = float(np.mean([r["f1"] for r in e["dev"]]))
        levels[a]["dev_turns"] = float(np.mean([r["turns"] for r in e["dev"]]))
    P = {a: [p] for a, p in probs.items()}
    from chv.cf_4_analysis import PROB_METRICS
    plev = {a: {f"{m}|{s}": float(_matrix(ev, "heldout", m, SUBSETS[s])[1].mean()) for m in PROB_METRICS
                for s in ("answer", "search", "near_tie")} for a, ev in P.items()}
    pcomp = {f"{a}-{b}": {f"logodds_answer|{s}": compare(P[a], P[b], "logodds_answer", s, n_boot)
                          for s in ("answer", "search", "near_tie")} for a, b in pairs if a in P and b in P}
    return {"levels": levels, "heldout": held, "dev": dev, "probs": {"levels": plev, "comparisons": pcomp}}


def analyze5(runs: str, evdir: str) -> Dict:
    R, E = Path(runs), Path(evdir)
    logs, finals, teacher = {}, {}, {}
    for a in ARMS5:
        d = R / f"cf5_{a}_s17"
        logs[a] = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
        finals[a] = json.loads((d / "dp_fit_final.json").read_text())
        if (d / "dp_teacher.json").exists():
            teacher[a] = json.loads((d / "dp_teacher.json").read_text())
    fit = fit_report(logs, finals, teacher)
    evals = {a: json.loads((E / f"{a}_s17.json").read_text()) for a in ARMS5}
    for a, f in (("grpo", "grpo_s17"), ("cond4c", "cond4c_s17"), ("fixed4c", "fixed4c_s17"), ("pi0", "pi0")):
        evals[a] = json.loads((E / f"{f}.json").read_text())
    probs = {a: json.loads(f.read_text()) for a, f in ((p.stem[len("probs_"):], p) for p in E.glob("probs_*.json"))}
    probs = {k.replace("_s17", ""): v for k, v in probs.items()}
    rep = {"fit": fit, "decision": {a: fit[a]["channel_established"] for a in ARMS5 if a != "distill_fixed"},
           **heldout_report(evals, probs)}
    rep["adapters"] = {a: {k: v for k, v in e.items() if k not in ("heldout", "dev")} for a, e in evals.items()}
    rep["prob_adapters"] = {a: {k: v for k, v in p.items() if k != "heldout"} for a, p in probs.items()}
    return rep
