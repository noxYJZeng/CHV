"""Separate the two sampling sources behind an unstable skill ranking (diagnostic).

For candidate skills (``write_skills --n N``) of a few source episodes, every candidate is scored by
the frozen pi_0 on up to ``n_max`` selection and ``n_max`` validation states (disjoint halves of the
bank's same-type, cross-question states with unequal returns). For each set size n in ``--sizes``:

  target sampling   per source, rank correlation over candidates between the mean score on the first
                    n selection states and on the first n validation states (different states, full R)
  label reliability per source, rank correlation over candidates between the score on the same first
                    n selection states computed from two disjoint halves of the continuations
                    (even vs odd continuation columns; each half has R/2 continuations)
  selection gain    validation score (all n_max states) of the candidate chosen on n selection states,
                    minus the source's mean candidate; bootstrap 95% CI over sources

Scores: ``ha`` (state HA) and ``cov`` (the training reward Cov(sigma(5 Delta), G)).

  python -m chv.scripts.reliability --bank banks/train_hotpotqa_only.jsonl --skills cands.jsonl \
      --scorer $PI0 --out_dir eval/diag/reliability_sft
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from chv.scripts.candidate_search import pick_targets, spearman, split_halves

SCORES = ("ha", "cov")


def _mean(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _ci(x: np.ndarray, rng: np.random.Generator, B: int = 2000):
    boot = [np.mean(rng.choice(x, len(x))) for _ in range(B)]
    return [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]


def summarize(rows: List[Dict], sizes: Sequence[int], seed: int = 0) -> Dict:
    """rows: one per candidate with per-state arrays ``{score}_{set}_{labels}``, set in sel/val, labels in
    full/A/B (A and B only needed for sel)."""
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source_qid"]].append(r)
    rng = np.random.default_rng(seed)
    out = {"n_sources": len(by_src), "n_candidates": len(rows)}
    for n in sizes:
        res = {}
        for sc in SCORES:
            tgt, lab, gain = [], [], []
            for cands in by_src.values():
                sel = [_mean(c[f"{sc}_sel_full"][:n]) for c in cands]
                val = [_mean(c[f"{sc}_val_full"][:n]) for c in cands]
                a = [_mean(c[f"{sc}_sel_A"][:n]) for c in cands]
                b = [_mean(c[f"{sc}_sel_B"][:n]) for c in cands]
                val_all = np.array([_mean(c["ha_val_full"]) for c in cands])
                tgt.append(spearman(sel, val))
                lab.append(spearman(a, b))
                if np.isfinite(sel).any():
                    gain.append(val_all[int(np.nanargmax(sel))] - np.nanmean(val_all))
            gain = np.array(gain)
            res[sc] = {"target_sampling_rho": _mean(tgt), "label_reliability_rho": _mean(lab),
                       "selection_gain_val_ha": float(gain.mean()), "selection_gain_ci95": _ci(gain, rng)}
        out[f"n={n}"] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--skills", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--n_max", type=int, default=32)
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 16, 32])
    ap.add_argument("--returns", choices=["em", "f1"], default="f1")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chv.fork import Fork
    from chv.ha import state_pair_score
    from chv.returns import returns_matrix
    from chv.reward import fork_covariance
    from chv.scorer import DeltaScorer

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    forks_all = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    mats = {f.fork_id: returns_matrix(f, args.returns) for f in forks_all}
    G = {k: {"full": m.mean(1), "A": m[:, 0::2].mean(1), "B": m[:, 1::2].mean(1)} for k, m in mats.items()}
    forks = [f for f in forks_all if np.ptp(G[f.fork_id]["full"]) > 0]
    half = split_halves(forks)
    skills = [json.loads(l) for l in Path(args.skills).read_text().splitlines()]

    tok = AutoTokenizer.from_pretrained(args.scorer)
    model = AutoModelForCausalLM.from_pretrained(args.scorer, torch_dtype=torch.bfloat16, device_map="cuda")
    scorer = DeltaScorer(model, tok, batch_size=args.batch_size)
    base = {}

    def delta(fk, skill):
        resps = [s.response for s in fk.siblings]
        if fk.fork_id not in base:
            base[fk.fork_id] = scorer.mean_logprobs([fk.prompt] * len(resps), resps)
        return scorer.deltas(fk.prompt, resps, skill, base=base[fk.fork_id]) if skill else np.zeros(len(resps))

    def ha(d, g):
        s = state_pair_score(d, g)
        return float("nan") if s is None else s

    targets_by_src, rows = {}, []
    src_type = {s["source_qid"]: s["source_type"] for s in skills}
    with open(out / "candidates.jsonl", "w") as fo:
        for s in skills:
            key = s["source_qid"]
            if key not in targets_by_src:
                rng = random.Random(f"{args.seed}:{key}")
                targets_by_src[key] = pick_targets(forks, half, key, src_type[key], args.n_max, rng)
            rec = {"writer": s["writer"], "source_qid": key, "sample": s.get("sample", 0), "skill": s["skill"]}
            for h, tg in targets_by_src[key].items():
                ds = [delta(f, s["skill"]) for f in tg]
                for lab in (("full", "A", "B") if h == "sel" else ("full",)):
                    rec[f"ha_{h}_{lab}"] = [ha(d, G[f.fork_id][lab]) for d, f in zip(ds, tg)]
                    rec[f"cov_{h}_{lab}"] = [fork_covariance(d, G[f.fork_id][lab]) for d, f in zip(ds, tg)]
            rows.append(rec)
            fo.write(json.dumps(rec) + "\n")
    summary = summarize(rows, args.sizes, seed=args.seed)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
