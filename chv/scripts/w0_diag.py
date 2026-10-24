"""Post-hoc diagnosis of the W0 failure from the existing logs only (CPU; no new generations). Does not change the
frozen W0 decision.

  python -m chv.scripts.w0_diag --out results/w0

1. Action mix and F1 by executed type, per A-table best type and condition, plus a shift-share split of
   D-text - none into a type-mix part and a within-type part.
2. D-act - none split into: sibling sampling noise (mean of all valid siblings - none), type selection (mean of
   the best type's siblings - all valid siblings) and within-type content selection (D-act - best type's mean).
   All sibling values on the B half. Answer siblings end the episode, so their A and B returns are identical and
   the within-type selection on answer states is selected and scored on the same values.
3. D-text executions vs natural siblings of the same type (indirect: the executed responses / queries were not
   logged) and continuation lengths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CONDS = ("none", "dtext", "generic", "shuffled")
TYPES = ("search", "answer", "invalid")
N_BOOT = 10_000


def _sib_type(a: str) -> str:
    a = (a or "").lstrip()
    return "search" if a.startswith("<search>") else ("answer" if a.startswith("<answer>") else "invalid")


def _boot(d, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    b = d[np.random.default_rng(seed).integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    return {"mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": int(len(d))}


def load(out: Path):
    rows = [json.loads(l) for l in (out / "state_rows.jsonl").read_text().splitlines()]
    bank = {json.loads(l)["qid"]: json.loads(l) for l in (out / "bank.jsonl").read_text().splitlines()}
    built = json.loads((out / "guidance.json").read_text())["built"]
    ex = {c: {json.loads(l)["qid"]: json.loads(l)["execs"] for l in (out / f"exec_{c}.jsonl").read_text().splitlines()}
          for c in CONDS}
    return rows, bank, built, ex


def mix(rows, ex, keep):
    """Per condition: type shares (state-averaged) and pooled F1 / steps by executed type."""
    res = {}
    for c in CONDS:
        es = [e for r in rows if keep(r) for e in ex[c][r["qid"]]]
        res[c] = {"n_exec": len(es)}
        for t in TYPES:
            sel = [e for e in es if e["type"] == t]
            res[c][t] = {"share": len(sel) / len(es), "f1": float(np.mean([e["f1"] for e in sel])) if sel else None,
                         "steps": float(np.mean([e["steps"] for e in sel])) if sel else None, "n": len(sel)}
        res[c]["f1"] = float(np.mean([e["f1"] for e in es]))
    return res


def shift_share(m, a="dtext", b="none"):
    """F1_a - F1_b = sum_t (p_a - p_b) f_b  [mix]  +  sum_t p_a (f_a - f_b)  [within type]."""
    mx = wi = 0.0
    for t in TYPES:
        pa, pb = m[a][t]["share"], m[b][t]["share"]
        fa, fb = m[a][t]["f1"], m[b][t]["f1"]
        fb = fb if fb is not None else 0.0
        fa = fa if fa is not None else fb
        mx += (pa - pb) * fb
        wi += pa * (fa - fb)
    return {"total": m[a]["f1"] - m[b]["f1"], "mix": mx, "within_type": wi}


def state_shares(rows, keep, cond, t):
    return np.array([r["next_type"][cond][t] / 8 for r in rows if keep(r)], float)


def dact_parts(rows, bank, built):
    out = []
    for r, d in zip(rows, built):
        if d["best"] is None:
            continue
        sib = bank[r["qid"]]["siblings"]
        ty = [_sib_type(s["action"]) for s in sib]
        bm = [float(np.mean(s["f1_B"])) for s in sib]
        am = [float(np.mean(s["f1_A"])) for s in sib]
        valid = [k for k, t in enumerate(ty) if t != "invalid"]
        same = [k for k in valid if ty[k] == d["best_type"]]
        other = [k for k in valid if ty[k] != d["best_type"]]
        out.append({"qid": r["qid"], "best_type": d["best_type"], "none": r["f1_none"], "dtext": r["f1_dtext"],
                    "valid_mean": float(np.mean([bm[k] for k in valid])),
                    "type_mean": float(np.mean([bm[k] for k in same])),
                    "other_mean": float(np.mean([bm[k] for k in other])) if other else float("nan"),
                    "dact": bm[d["best"]], "dact_A": am[d["best"]], "n_same": len(same), "n_other": len(other),
                    "n_distinct_same": len({_norm_action(sib[k]["action"]) for k in same})})
    return out


def _norm_action(a: str) -> str:
    return " ".join((a or "").lower().split())


def decompose(parts, keep):
    p = [x for x in parts if keep(x)]
    g = lambda f: _boot([f(x) for x in p])
    return {"n": len(p),
            "dact-none": g(lambda x: x["dact"] - x["none"]),
            "sampling (valid_mean-none)": g(lambda x: x["valid_mean"] - x["none"]),
            "type selection (type_mean-valid_mean)": g(lambda x: x["type_mean"] - x["valid_mean"]),
            "within-type selection (dact-type_mean)": g(lambda x: x["dact"] - x["type_mean"]),
            "best type vs other type (type_mean-other_mean)": g(lambda x: x["type_mean"] - x["other_mean"]),
            "winner's curse (dact_A-dact_B)": g(lambda x: x["dact_A"] - x["dact"]),
            "dtext-type_mean": g(lambda x: x["dtext"] - x["type_mean"]),
            "n_same_mean": float(np.mean([x["n_same"] for x in p])),
            "n_distinct_same_mean": float(np.mean([x["n_distinct_same"] for x in p])),
            "share_single_sibling_type": float(np.mean([x["n_same"] == 1 for x in p]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/w0")
    args = ap.parse_args()
    out = Path(args.out)
    rows, bank, built, ex = load(out)
    subsets = {"all": lambda r: r["best_type"] is not None, "best_search": lambda r: r["best_type"] == "search",
               "best_answer": lambda r: r["best_type"] == "answer"}
    rep = {"mix": {}, "shift_share": {}, "share_diff": {}, "dact": {}}
    for s, keep in subsets.items():
        m = mix(rows, ex, keep)
        rep["mix"][s] = m
        rep["shift_share"][s] = {f"{a}-none": shift_share(m, a) for a in ("dtext", "generic", "shuffled")}
        rep["share_diff"][s] = {f"{a}-none {t}": _boot(state_shares(rows, keep, a, t) - state_shares(rows, keep, "none", t))
                                for a in ("dtext", "shuffled") for t in ("search", "answer")}
    parts = dact_parts(rows, bank, built)
    for s, keep in subsets.items():
        rep["dact"][s] = decompose(parts, keep)
    # natural sibling steps after the fork action (per continuation) by type, for comparison with execution steps
    st = {t: [] for t in ("search", "answer")}
    for r in rows:
        for sb in bank[r["qid"]]["siblings"]:
            t = _sib_type(sb["action"])
            if t in st:
                st[t].append(sb["env_steps"] / len(sb["answers"]))
    rep["sibling_steps"] = {t: float(np.mean(v)) for t, v in st.items()}
    (out / "diag.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
