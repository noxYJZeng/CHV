"""Type values and answer-free guidance at a decision state (chv/CF_PLAN.md, step 1a).

Type value V_type(h): expected return when the current policy takes an action of type ``search`` or
``answer`` at state h, with the concrete query or answer re-sampled in every repetition. This is not the
value of one fixed action; that is the action-value bank in ``chv/fork.py``.

Type-forced resampling (one repetition): sample a natural response at h. If its type is already the
target type, keep it. Otherwise keep its text up to and including the first ``</think>`` (empty if there
is none), append the target tag, and let the same policy generate the query or answer up to the closing
tag. The episode is then continued by the policy, without guidance, to the end.

The policy object needs ``generate(prompts, n, temperature, seed)`` (as everywhere in chv) and
``generate_partial(prompts, partials, stops, temperature, seed) -> List[str]``, which continues each
assistant response from ``partials[i]`` and returns only the new text, up to and including ``stops[i]``.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from agent_system.environments.env_package.search.projection import search_projection
from chv.fork import final_answer
from chv.returns import f1_score
from chv.search_episode import Episode, build_prompt, prefix, run_episodes

TYPES = ("search", "answer")
DECISIVE_MIN = 0.2  # |D_A| at or above this: decisive state; below: near-tie, reported separately
PRIMARY_CELL = "pi0|L1|all"  # Amendment 2 of CF_PLAN.md (was pi0|Lall|all)
MIN_DECISIVE = 30  # contrast-sufficiency rule for the primary cell, frozen with Amendment 2
MIN_LABEL_SHARE = 0.10
L0_CONFIRM_CELL = "pi0|L0|all"  # Step 1a-L0 confirmation (CF_PLAN.md), fixed before its run
GUIDANCE = {
    "search": ("Guidance for this step: the information so far is not sufficient. "
               "Search for the missing fact before answering."),
    "answer": ("Guidance for this step: the information so far is sufficient. "
               "Give your final answer now instead of searching again."),
}


def action_type(response: str) -> str:
    """Type of the action the environment executes for ``response`` (SEED's projection)."""
    a = search_projection([response])[0][0]
    return "search" if a.startswith("<search>") else ("answer" if a.startswith("<answer>") else "invalid")


def forced_partial(response: str, target: str) -> Optional[str]:
    """None if ``response`` already has the target type; else the partial response to continue from."""
    if action_type(response) == target:
        return None
    head = response.split("</think>", 1)[0] + "</think>" if "</think>" in response else ""
    return f"{head}<{target}>"


def type_forced_responses(policy, prompts: Sequence[str], targets: Sequence[str], temperature: float,
                          seed: int) -> List[Dict]:
    """One independent type-forced repetition per (prompt, target) entry."""
    nat = [o[0] for o in policy.generate(list(prompts), n=1, temperature=temperature, seed=seed)]
    out = [{"response": r, "natural_type": action_type(r), "forced": False} for r in nat]
    idx = [i for i, (r, t) in enumerate(zip(nat, targets)) if action_type(r) != t]
    if idx:
        partials = [forced_partial(nat[i], targets[i]) for i in idx]
        comps = policy.generate_partial([prompts[i] for i in idx], partials, [f"</{targets[i]}>" for i in idx],
                                        temperature=temperature, seed=seed + 1)
        for i, p, c in zip(idx, partials, comps):
            out[i].update(response=p + c, forced=True)
    for o, t in zip(out, targets):
        o["type"] = action_type(o["response"])
        o["type_ok"] = o["type"] == t
    return out


def golds(ep: Episode) -> List[str]:
    gt = ep.q.ground_truth
    return list(gt["target"] if isinstance(gt, dict) else gt)


def continue_with(states: Sequence[Episode], responses: Sequence[str], policy, env_factory, temperature: float,
                  seed: int) -> List[Dict]:
    """Execute ``responses[i]`` at ``states[i]``, then continue with the policy (no guidance) to the end."""
    eps = run_episodes([prefix(s, len(s.turns)) for s in states], policy, env_factory, forced_first=list(responses),
                       temperature=temperature, seed=seed)
    return [{"f1": f1_score(final_answer(ep), golds(ep)), "em": float(ep.reward or 0.0),
             "steps": len(ep.turns) - len(s.turns), "answer": final_answer(ep)} for ep, s in zip(eps, states)]


# ---------------------------------------------------------------------------------------------- measurement
def measure_types(states: Sequence[Episode], policy, env_factory, reps: int, temperature: float, seed: int,
                  history_length: Optional[int] = None) -> List[Dict[str, List[Dict]]]:
    """``reps`` type-forced repetitions per type and state: out[i][type] = list of samples (with returns)."""
    prompts = [build_prompt(s.q.question, s.turns) for s in states]
    jobs = [(i, t) for i in range(len(states)) for t in TYPES for _ in range(reps)]
    samples = type_forced_responses(policy, [prompts[i] for i, _ in jobs], [t for _, t in jobs], temperature, seed)
    rets = continue_with([states[i] for i, _ in jobs], [s["response"] for s in samples], policy, env_factory,
                         temperature, seed + 2)
    out: List[Dict[str, List[Dict]]] = [{t: [] for t in TYPES} for _ in states]
    for (i, t), s, r in zip(jobs, samples, rets):
        out[i][t].append({**s, **r})
    return out


def measure_guidance(states: Sequence[Episode], guidance: Sequence[Optional[str]], policy, env_factory, n: int,
                     temperature: float, seed: int) -> List[List[Dict]]:
    """``n`` executions per state: next action sampled with ``guidance[i]`` (a type in GUIDANCE, or None for
    no guidance) inserted as SEED's teacher prompt, then continued without guidance."""
    from chv.scorer import skill_prompt

    prompts = []
    for s, g in zip(states, guidance):
        p = build_prompt(s.q.question, s.turns)
        prompts.append(skill_prompt(p, GUIDANCE[g]) if g else p)
    jobs = [i for i in range(len(states)) for _ in range(n)]
    resp = [o[0] for o in policy.generate([prompts[i] for i in jobs], n=1, temperature=temperature, seed=seed)]
    rets = continue_with([states[i] for i in jobs], resp, policy, env_factory, temperature, seed + 2)
    out: List[List[Dict]] = [[] for _ in states]
    for i, r, x in zip(jobs, resp, rets):
        out[i].append({"response": r, "type": action_type(r), **x})
    return out


# ----------------------------------------------------------------------------------------------- guidance
def type_values(samples: Dict[str, List[Dict]], metric: str = "f1") -> Dict[str, float]:
    """Mean return per type over repetitions that really had the type (failed forcing is excluded)."""
    return {t: float(np.mean([s[metric] for s in samples[t] if s["type_ok"]])) if any(s["type_ok"] for s in samples[t])
            else float("nan") for t in TYPES}


def assign_guidance(records: List[Dict], seed: int = 2027, min_gap: float = DECISIVE_MIN) -> None:
    """In place: D_A, decisive, correct and shuffled guidance from the A half. Shuffled = the correct
    guidance types permuted over the decisive states of the same (policy, layer, source) cell."""
    for r in records:
        v = type_values(r["A"])
        d = v["search"] - v["answer"]
        r["D_A"] = d
        r["decisive"] = bool(np.isfinite(d) and abs(d) >= min_gap)
        r["correct"] = ("search" if d > 0 else "answer") if r["decisive"] else None
        r["shuffled"] = None
    rng = random.Random(seed)
    cells = defaultdict(list)
    for r in records:
        if r["decisive"]:
            cells[(r["policy"], r["layer"], r["data_source"])].append(r)
    for key in sorted(cells):
        rs = cells[key]
        types = [r["correct"] for r in rs]
        rng.shuffle(types)
        for r, t in zip(rs, types):
            r["shuffled"] = t


# ----------------------------------------------------------------------------------------------- analysis
def state_stats(r: Dict, metric: str = "f1") -> Dict:
    vA, vB = type_values(r["A"], metric), type_values(r["B"], metric)
    mean = lambda xs: float(np.mean([x[metric] for x in xs])) if xs else float("nan")
    C = r["C"]
    out = {"qid": r["qid"], "decisive": r["decisive"], "D_A": vA["search"] - vA["answer"],
           "D_B": vB["search"] - vB["answer"], "none": mean(C["none"])}
    out["selection_gain"] = (vB[r["correct"]] - out["none"]) if r["decisive"] else 0.0
    if r["decisive"]:
        for g in ("correct", "shuffled"):
            out[g] = mean(C[g])
        for g in ("none", "correct", "shuffled"):
            out[f"match_{g}"] = float(np.mean([x["type"] == r["correct"] for x in C[g]]))
        out["guidance_gain"] = out["correct"] - out["shuffled"]
        out["correct_minus_none"] = out["correct"] - out["none"]
        out["shuffled_differs"] = r["shuffled"] != r["correct"]
        # auxiliary only: correct - shuffled on the states whose shuffled text differs from the correct one
        out["guidance_gain_differs"] = out["guidance_gain"] if out["shuffled_differs"] else float("nan")
    if "fixed" in C:  # Step 1a-L0: the fixed search text at every state
        out["fixed"] = mean(C["fixed"])
        out["fixed_minus_none"] = out["fixed"] - out["none"]
        if r["decisive"]:
            out["correct_minus_fixed"] = out["correct"] - out["fixed"]
            out["fixed_minus_none_dec"] = out["fixed_minus_none"]
            out["match_fixed"] = float(np.mean([x["type"] == r["correct"] for x in C["fixed"]]))
            # the only states where the correct text differs from the fixed one
            out["correct_minus_fixed_answer"] = out["correct_minus_fixed"] if r["correct"] == "answer" else float("nan")
    vAB = {t: float(np.nanmean([vA[t], vB[t]])) for t in TYPES}
    out["mean_D"] = vAB["search"] - vAB["answer"]
    out["oracle_gain"] = float(np.nanmax([vAB[t] for t in TYPES])) - out["none"]  # not cross-fitted: diagnostic
    out["forced_share"] = {t: float(np.mean([s["forced"] for s in r["A"][t] + r["B"][t]])) for t in TYPES}
    out["force_failed"] = sum(not s["type_ok"] for t in TYPES for s in r["A"][t] + r["B"][t])
    return out


def cluster_bootstrap(stats: List[Dict], key: str, only_decisive: bool, n_boot: int = 10_000,
                      seed: int = 0) -> Dict:
    """Mean of ``key`` over states (decisive ones only if asked), resampling questions with replacement."""
    rows = [s for s in stats if (s["decisive"] or not only_decisive) and np.isfinite(s.get(key, np.nan))]
    if not rows:
        return {"n_states": 0}
    by_q = defaultdict(list)
    for s in rows:
        by_q[s["qid"]].append(s[key])
    qids = sorted(by_q)
    sums = np.array([sum(by_q[q]) for q in qids])
    cnts = np.array([len(by_q[q]) for q in qids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(qids), size=(n_boot, len(qids)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return {"mean": float(sums.sum() / cnts.sum()), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "n_states": int(cnts.sum()), "n_questions": len(qids)}


def cell_report(records: List[Dict], metric: str = "f1", n_boot: int = 10_000) -> Dict:
    stats = [state_stats(r, metric) for r in records]
    dec = [s for s in stats if s["decisive"]]
    out = {"n_states": len(stats), "n_decisive": len(dec),
           "selection_gain": cluster_bootstrap(stats, "selection_gain", False, n_boot),
           "guidance_gain": cluster_bootstrap(stats, "guidance_gain", True, n_boot),
           "correct_minus_none": cluster_bootstrap(stats, "correct_minus_none", True, n_boot),
           "guidance_gain_differs": cluster_bootstrap(stats, "guidance_gain_differs", True, n_boot)}
    out["labels"] = label_shares(stats)
    if any("fixed" in x for x in stats):
        for key, only_dec in (("correct_minus_fixed", True), ("fixed_minus_none_dec", True),
                              ("fixed_minus_none", False), ("correct_minus_fixed_answer", True), ("match_fixed", True)):
            out[key] = cluster_bootstrap(stats, key, only_dec, n_boot)
    for g in ("none", "correct", "shuffled"):
        out[f"match_{g}"] = cluster_bootstrap(stats, f"match_{g}", True, n_boot)
    dA = np.array([s["D_A"] for s in stats])
    dB = np.array([s["D_B"] for s in stats])
    ok = np.isfinite(dA) & np.isfinite(dB)
    out["diagnostics"] = {
        "split_half_corr": float(np.corrcoef(dA[ok], dB[ok])[0, 1]) if ok.sum() > 2 and dA[ok].std() and dB[ok].std()
        else float("nan"),
        "decisive_sign_agreement": float(np.mean([np.sign(s["D_A"]) == np.sign(s["D_B"]) for s in dec])) if dec
        else float("nan"),
        "mean_D": cluster_bootstrap(stats, "mean_D", False, n_boot),
        "oracle_gain": cluster_bootstrap(stats, "oracle_gain", False, n_boot),
        "forced_share": {t: float(np.mean([s["forced_share"][t] for s in stats])) for t in TYPES},
        "force_failed": int(sum(s["force_failed"] for s in stats)),
        "correct_type_share": {t: float(np.mean([s["D_A"] > 0 if t == "search" else s["D_A"] < 0 for s in dec]))
                               for t in TYPES} if dec else {},
        "shuffled_differs": float(np.mean([s["shuffled_differs"] for s in dec])) if dec else float("nan"),
    }
    return out


def label_shares(stats: List[Dict]) -> Dict:
    """Shares of the A-half labels (search / answer / near-tie) over all states, and of decisive states whose
    shuffled guidance differs from the correct one."""
    n, dec = len(stats), [s for s in stats if s["decisive"]]
    return {"n_states": n, "n_decisive": len(dec),
            "search": sum(s["D_A"] > 0 for s in dec) / n if n else float("nan"),
            "answer": sum(s["D_A"] < 0 for s in dec) / n if n else float("nan"),
            "near_tie": (n - len(dec)) / n if n else float("nan"),
            "shuffled_differs": float(np.mean([s["shuffled_differs"] for s in dec])) if dec else float("nan")}


def contrast_sufficient(labels: Dict) -> bool:
    """Frozen before the formal 1a run: correct vs shuffled carries state information only if there are at
    least MIN_DECISIVE decisive states and each label is at least MIN_LABEL_SHARE of them."""
    k = labels["n_decisive"]
    if k < MIN_DECISIVE:
        return False
    n = labels["n_states"]
    return min(labels["search"], labels["answer"]) * n / k >= MIN_LABEL_SHARE


def full_report(records: List[Dict], n_boot: int = 10_000) -> Dict:
    """Primary cell (Amendment 2): pi_0, L1, sources pooled. Every (policy, layer, source) cell and margin follows."""
    out = {}
    for metric in ("f1", "em"):
        rep = {}
        for pol in sorted({r["policy"] for r in records}):
            for layer in ("all", 0, 1):
                for src in ("all", "nq", "hotpotqa"):
                    rs = [r for r in records if r["policy"] == pol and (layer == "all" or r["layer"] == layer)
                          and (src == "all" or r["data_source"] == src)]
                    if rs:
                        rep[f"{pol}|L{layer}|{src}"] = cell_report(rs, metric, n_boot)
        out[metric] = rep
    return out


def primary_decision(report: Dict, primary: str = PRIMARY_CELL) -> Dict:
    """Frozen rule (CF_PLAN.md, Amendment 2). Gates: 95% CI lower bounds of the selection gain and of
    correct - shuffled both > 0, F1. If the contrast is insufficient, the guidance gate is not evaluable and
    1b does not start; the primary cell is not changed. correct - none and the shuffled-differs subset are
    reported, not gated."""
    cell = report["f1"][primary]
    pos = lambda b: bool(b.get("n_states") and b["ci95"][0] > 0)
    enough = contrast_sufficient(cell["labels"])
    sel, gui = pos(cell["selection_gain"]), pos(cell["guidance_gain"])
    return {"cell": primary, "labels": cell["labels"], "contrast_sufficient": enough,
            "selection_gain_positive": sel, "guidance_gain_positive": gui if enough else None,
            "correct_minus_none": cell["correct_minus_none"], "guidance_gain_differs": cell["guidance_gain_differs"],
            "proceed_to_1b": bool(sel and gui and enough)}


def l0_confirm_decision(report: Dict, cell: str = L0_CONFIRM_CELL) -> Dict:
    """Frozen rule of the 1a-L0 confirmation (CF_PLAN.md). F1, decisive states, each decisive state equal
    weight. G1 = correct - none, G2 = correct - fixed search text; a gate passes if its 95% CI lower bound > 0.
      G1 and G2 -> "conditional": 1b on this L0 distribution;
      G1 only   -> "generic": correct guidance helps but is not separated from the fixed search text;
      else      -> "not_replicated": stop this guidance variant."""
    c = report["f1"][cell]
    pos = lambda b: bool(b.get("n_states") and b["ci95"][0] > 0)
    g1, g2 = pos(c["correct_minus_none"]), pos(c["correct_minus_fixed"])
    outcome = "conditional" if g1 and g2 else ("generic" if g1 else "not_replicated")
    return {"cell": cell, "labels": c["labels"], "G1_correct_minus_none": c["correct_minus_none"],
            "G2_correct_minus_fixed": c["correct_minus_fixed"], "G1_positive": g1, "G2_positive": g2,
            "correct_minus_shuffled": c["guidance_gain"], "fixed_minus_none_decisive": c["fixed_minus_none_dec"],
            "fixed_minus_none_all": c["fixed_minus_none"], "correct_minus_fixed_answer_labelled":
            c["correct_minus_fixed_answer"], "selection_gain": c["selection_gain"], "outcome": outcome}
