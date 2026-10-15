"""State-conditioned skill selection with a fixed library (diagnostic; plan: chv/DIAG_KNN_PLAN.md).

Subcommands
  sources   seeded training source episodes per data source for the library writers
  library   assemble the fixed per-type library from write_skills outputs
  score     Delta of every library skill on every sibling of every bank state of the same type
  analyze   selectors/baselines trained on the training bank, evaluated on an evaluation bank

  python -m chv.scripts.knn_selector sources --episodes banks/train_episodes.jsonl --out_dir lib
  python -m chv.scripts.knn_selector library --skills lib/strong.jsonl lib/sft.jsonl lib/noexp.jsonl --out lib/library.jsonl
  python -m chv.scripts.knn_selector score --bank banks/train.jsonl --library lib/library.jsonl --scorer $PI0 --out lib/train_deltas.jsonl
  python -m chv.scripts.knn_selector analyze --train_bank banks/train.jsonl --train_deltas lib/train_deltas.jsonl \
      --eval_bank banks/dev.jsonl --eval_deltas lib/dev_deltas.jsonl --out lib/report_dev.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

NONE = "none"
DIM = 256
K_NEIGHBORS = 5


# ----------------------------------------------------------------------------- library
def cmd_sources(args):
    from chv.search_episode import Episode

    eps = [Episode.from_dict(json.loads(l)) for l in Path(args.episodes).read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for ep in eps:
        by[ep.q.data_source].append(ep)
    rng = random.Random(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    files = {"strong": [], "sft": [], "noexp": []}
    for t in sorted(by):
        pick = rng.sample(by[t], 2 * args.per_writer)
        for name, chunk in (("strong", pick[:args.per_writer]), ("sft", pick[args.per_writer:])):
            files[name] += [{"target_fork_id": f"lib:{t}:{name}:{i}", "source": ep.to_dict()} for i, ep in enumerate(chunk)]
        files["noexp"].append({"target_fork_id": f"lib:{t}:noexp", "source": pick[0].to_dict()})  # type only is used
    for name, rows in files.items():
        (out / f"src_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(name, len(rows))


def cmd_library(args):
    lib = []
    for path in args.skills:
        for l in Path(path).read_text().splitlines():
            r = json.loads(l)
            if not r["skill"]:
                continue
            lib.append({"lib_id": f"{r['writer']}:{r['target_fork_id']}:{r.get('sample', 0)}",
                        "data_source": r["source_type"], "writer": r["writer"], "skill": r["skill"]})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in lib))
    print({t: sum(r["data_source"] == t for r in lib) for t in sorted({r["data_source"] for r in lib})})


def load_library(path) -> Dict[str, List[Dict]]:
    by = defaultdict(list)
    for l in Path(path).read_text().splitlines():
        r = json.loads(l)
        by[r["data_source"]].append(r)
    return by


# ----------------------------------------------------------------------------- scoring
def cmd_score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chv.fork import Fork
    from chv.scorer import DeltaScorer

    lib = load_library(args.library)
    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained(args.scorer)
    model = AutoModelForCausalLM.from_pretrained(args.scorer, torch_dtype=torch.bfloat16, device_map="cuda")
    scorer = DeltaScorer(model, tok, batch_size=args.batch_size)
    with open(args.out, "w") as f:
        for fk in forks:
            resps = [s.response for s in fk.siblings]
            base = scorer.mean_logprobs([fk.prompt] * len(resps), resps)
            for r in lib[fk.data_source]:
                d = scorer.deltas(fk.prompt, resps, r["skill"], base=base)
                f.write(json.dumps({"fork_id": fk.fork_id, "lib_id": r["lib_id"], "deltas": d.tolist()}) + "\n")


# ----------------------------------------------------------------------------- selection
def embed(text: str) -> np.ndarray:
    """SkillApt-E v1 state representation: unigrams + adjacent bigrams, signed SHA-256 hashing, L2 norm."""
    toks = text.lower().split()
    feats = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    v = np.zeros(DIM)
    for x in feats:
        h = int(hashlib.sha256(x.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0 if (h >> 8) & 1 else -1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def state_text(fork) -> str:
    parts = [fork.state["q"]["question"]]
    for t in fork.state.get("turns", []):
        t = t if isinstance(t, dict) else t.__dict__
        parts += [t.get("response", ""), t.get("information") or ""]
    return " ".join(parts)


def knn_score(sim: np.ndarray, y: np.ndarray, k: int = K_NEIGHBORS) -> float:
    """p = (0.5 + sum w y) / (1 + sum w) over the k most similar training states, w = max(0, cos)."""
    ok = np.isfinite(y)
    sim, y = sim[ok], y[ok]
    if sim.size == 0:
        return 0.5
    idx = np.argsort(-sim, kind="mergesort")[:k]
    w = np.maximum(0.0, sim[idx])
    return float((0.5 + np.sum(w * y[idx])) / (1.0 + np.sum(w)))


def top_action_return(delta: Sequence[float], g: Sequence[float]) -> float:
    """Return of the top-Delta sibling, averaged over ties (no skill -> mean sibling return)."""
    d, g = np.asarray(delta, float), np.asarray(g, float)
    return float(g[np.isclose(d, d.max(), atol=1e-6, rtol=0)].mean())


def _state_ha(delta, g) -> float:
    from chv.ha import state_pair_score

    s = state_pair_score(delta, g)
    return float("nan") if s is None else s


def _matrices(fork, kind: str, split: str):
    """(selection labels, evaluation labels) K x R matrices for one evaluation fork.
    split='halves': half A / half B of the continuations; 'outcome': returns / independent outcome bank."""
    from chv.returns import f1_score, returns_matrix

    m = returns_matrix(fork, kind)
    if split == "halves":
        return m, m[:, 0::2], m[:, 1::2]
    golds = list(fork.state["q"]["ground_truth"]["target"])
    if kind == "f1":
        o = np.asarray([[f1_score(a, golds) for a in s.answers[len(s.returns):len(s.returns) + len(s.outcome_returns)]]
                        for s in fork.siblings], float)
    else:
        o = np.asarray([s.outcome_returns for s in fork.siblings], float)
    return m, m, o


def _load(bank, deltas):
    from chv.fork import Fork

    forks = {f.fork_id: f for f in (Fork.from_dict(json.loads(l)) for l in Path(bank).read_text().splitlines())}
    D = defaultdict(dict)
    for l in Path(deltas).read_text().splitlines():
        r = json.loads(l)
        D[r["fork_id"]][r["lib_id"]] = np.asarray(r["deltas"], float)
    return forks, D


def _boot(diffs: np.ndarray, strata: List[str], rng, B: int = 10_000):
    by = defaultdict(list)
    for i, s in enumerate(strata):
        by[s].append(i)
    groups = [np.asarray(v) for v in by.values()]
    draws = np.empty(B)
    for b in range(B):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        draws[b] = diffs[idx].mean()
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def cmd_analyze(args):
    from chv.returns import returns_matrix

    lib = load_library(args.library)
    tr_forks, tr_D = _load(args.train_bank, args.train_deltas)
    ev_forks, ev_D = _load(args.eval_bank, args.eval_deltas)

    # training labels: state HA per (skill, state) with full R
    tr_G = {k: returns_matrix(f, args.returns).mean(1) for k, f in tr_forks.items()}
    tr_ids = {t: [k for k, f in tr_forks.items() if f.data_source == t and np.ptp(tr_G[k]) > 0 and k in tr_D] for t in lib}
    Y = {t: {r["lib_id"]: np.array([_state_ha(tr_D[k][r["lib_id"]], tr_G[k]) for k in tr_ids[t]]) for r in lib[t]} for t in lib}
    E_tr = {t: np.stack([embed(state_text(tr_forks[k])) for k in tr_ids[t]]) for t in lib}
    best_fixed = {t: max(Y[t], key=lambda s: (np.nanmean(Y[t][s]), s)) for t in lib}
    train_mean = {t: {s: float(np.nanmean(v)) for s, v in Y[t].items()} for t in lib}

    split = "outcome" if args.split == "auto" and all(f.siblings[0].outcome_returns for f in ev_forks.values()) else (
        "halves" if args.split == "auto" else args.split)
    rows = []
    for k, f in ev_forks.items():
        t = f.data_source
        full, sel_m, eval_m = _matrices(f, args.returns, split)
        g_full, g_sel, g_eval = full.mean(1), sel_m.mean(1), eval_m.mean(1)
        # primary HA uses the selection-side labels when the evaluation-side ones are held out for the action check
        g_ha = g_full if split == "outcome" else g_sel
        if np.ptp(g_ha) == 0:
            continue
        sim = E_tr[t] @ embed(state_text(f))
        p = {s: knn_score(sim, Y[t][s]) for s in Y[t]}
        best_p = max(p.values())
        knn = NONE if best_p <= 0.5 else sorted(s for s in p if p[s] == best_p)[0]
        load_best = best_fixed[t] if p[best_fixed[t]] > 0.5 else NONE
        zero = np.zeros(len(f.siblings))
        delta = {s: ev_D[k][s] for s in Y[t]}
        delta[NONE] = zero
        ha = {s: _state_ha(d, g_ha) for s, d in delta.items()}
        act = {s: top_action_return(d, g_eval) for s, d in delta.items()}
        # oracle: choose with half A (selection side), evaluate with the held-out side
        ha_sel = {s: _state_ha(d, g_sel) for s, d in delta.items()}
        finite = {s: v for s, v in ha_sel.items() if np.isfinite(v)}
        top = max(finite.values()) if finite else None
        orc = [s for s, v in finite.items() if v == top] if finite else [NONE]
        ha_eval = {s: _state_ha(d, g_eval) for s, d in delta.items()}
        rows.append({
            "fork_id": k, "data_source": t, "knn": knn, "load_best": load_best,
            "ha": {"none": ha[NONE], "random": float(np.nanmean(list(ha.values()))), "best_fixed": ha[best_fixed[t]],
                   "knn_select": ha[knn], "knn_load_best": ha[load_best]},
            "act": {"none": act[NONE], "random": float(np.mean(list(act.values()))), "best_fixed": act[best_fixed[t]],
                    "knn_select": act[knn], "knn_load_best": act[load_best]},
            "oracle_ha_gain": float(np.nanmean([ha_eval[s] for s in orc]) - np.nanmean(list(ha_eval.values()))),
        })

    rng = np.random.default_rng(args.seed)
    strata = [r["data_source"] for r in rows]
    report = {"split": split, "n_states": len(rows), "returns": args.returns,
              "library_size": {t: len(v) for t, v in lib.items()},
              "best_fixed": best_fixed, "best_fixed_train_ha": {t: train_mean[t][best_fixed[t]] for t in lib},
              "n_train_states": {t: len(v) for t, v in tr_ids.items()},
              "knn_load_rate": float(np.mean([r["knn"] != NONE for r in rows])),
              "knn_choice_distinct": len({r["knn"] for r in rows}),
              "load_best_rate": float(np.mean([r["load_best"] != NONE for r in rows]))}
    for metric in ("ha", "act"):
        vals = {m: np.array([r[metric][m] for r in rows]) for m in rows[0][metric]}
        report[metric] = {m: float(np.nanmean(v)) for m, v in vals.items()}
        comps = {}
        for a, b in (("knn_select", "best_fixed"), ("knn_select", "none"), ("knn_load_best", "best_fixed"),
                     ("best_fixed", "none"), ("knn_select", "random")):
            d = vals[a] - vals[b]
            ok = np.isfinite(d)
            dd, ss = d[ok], [s for s, o in zip(strata, ok) if o]
            comps[f"{a}-{b}"] = {"diff": float(dd.mean()), "ci95": _boot(dd, ss, rng, args.B),
                                 "improved": float(np.mean(dd > 1e-9)), "tied": float(np.mean(np.abs(dd) <= 1e-9)),
                                 "worse": float(np.mean(dd < -1e-9))}
        report[f"{metric}_paired"] = comps
    og = np.array([r["oracle_ha_gain"] for r in rows])
    og = og[np.isfinite(og)]
    report["oracle_state_ha_gain"] = {"gain": float(og.mean()), "ci95": _boot(og, ["all"] * len(og), rng, args.B),
                                      "improved": float(np.mean(og > 1e-9)), "tied": float(np.mean(np.abs(og) <= 1e-9)),
                                      "worse": float(np.mean(og < -1e-9))}
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        Path(args.out).with_suffix(".rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sources"); s.add_argument("--episodes", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--per_writer", type=int, default=6); s.add_argument("--seed", type=int, default=2026)
    s = sub.add_parser("library"); s.add_argument("--skills", nargs="+", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("score"); s.add_argument("--bank", required=True); s.add_argument("--library", required=True)
    s.add_argument("--scorer", required=True); s.add_argument("--out", required=True); s.add_argument("--batch_size", type=int, default=8)
    s = sub.add_parser("analyze")
    for a in ("--library", "--train_bank", "--train_deltas", "--eval_bank", "--eval_deltas"):
        s.add_argument(a, required=True)
    s.add_argument("--returns", choices=["em", "f1"], default="f1")
    s.add_argument("--split", choices=["auto", "halves", "outcome"], default="auto",
                   help="auto: the outcome bank when present (audit), else continuation halves (dev)")
    s.add_argument("--B", type=int, default=10_000); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=None)
    args = ap.parse_args()
    {"sources": cmd_sources, "library": cmd_library, "score": cmd_score, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
