"""Candidate search: do transferable good skills exist in a writer's samples, and is "better skill" a
reliable signal? (diagnostic)

Input: ``write_skills --n N --temperature T`` output (N candidate skills per source episode). Every
candidate is scored by the frozen pi_0 on two disjoint sets of same-type, cross-question bank states:
a selection set and a validation set (the bank's states of each type are split in halves once, so the
two sets never share a state). Per candidate it records HA and the writer reward Cov(sigma(5 Delta), G)
on each set, and the summary reports

  sel_val_spearman     rank correlation of selection vs validation HA over all candidates
  within_source_rho    mean per-source rank correlation (is the ordering among one source's skills stable?)
  best_of_n_gain       validation HA of the selection-best candidate minus the source's mean candidate
                       (bootstrap 95% CI over sources)
  grpo4_top_agreement  for groups of 4 candidates (GRPO's M), how often the selection-best (by the
                       training reward on 4 states) is also validation-best; chance = 0.25
  val_ha_quantiles     validation HA of the selection-best candidates

  python -m chv.scripts.candidate_search --bank banks/dev.jsonl --skills cands_sft.jsonl --scorer $PI0 \
      --out_dir eval/dev/diag/cands_sft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def split_halves(forks) -> Dict[str, str]:
    """fork_id -> 'sel' or 'val', fixed by a hash so every writer uses the same split."""
    return {f.fork_id: ("sel" if int(hashlib.md5(f.fork_id.encode()).hexdigest(), 16) % 2 == 0 else "val") for f in forks}


def pick_targets(forks, half: Dict[str, str], src_qid: str, src_type: str, n: int, rng: random.Random):
    out = {}
    for h in ("sel", "val"):
        pool = [f for f in forks if half[f.fork_id] == h and f.data_source == src_type and f.qid != src_qid]
        out[h] = rng.sample(pool, min(n, len(pool)))
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(len(x))
    for v in np.unique(x):  # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def summarize(rows: List[Dict], seed: int = 0, B: int = 2000) -> Dict:
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source_qid"]].append(r)
    gains, rhos, best_val, agree = [], [], [], []
    rng = np.random.default_rng(seed)
    for cands in by_src.values():
        sel = np.array([c["ha_sel"] for c in cands]); val = np.array([c["ha_val"] for c in cands])
        best = int(np.argmax(sel))
        gains.append(val[best] - val.mean())
        best_val.append(val[best])
        rhos.append(spearman(sel, val))
        cov4_sel = np.array([c["cov_sel4"] for c in cands]); val_ha = val
        for g in range(0, len(cands) - 3, 4):
            s4, v4 = cov4_sel[g:g + 4], val_ha[g:g + 4]
            if np.ptp(s4) > 0 and np.ptp(v4) > 0:
                agree.append(float(np.argmax(s4) == np.argmax(v4)))
    gains = np.array(gains)
    boot = [rng.choice(gains, len(gains)).mean() for _ in range(B)]
    return {
        "n_sources": len(by_src), "n_candidates": len(rows),
        "mean_ha_sel": float(np.mean([r["ha_sel"] for r in rows])),
        "mean_ha_val": float(np.mean([r["ha_val"] for r in rows])),
        "sel_val_spearman": spearman([r["ha_sel"] for r in rows], [r["ha_val"] for r in rows]),
        "within_source_rho": float(np.nanmean(rhos)) if np.isfinite(rhos).any() else float("nan"),
        "best_of_n_gain": float(gains.mean()), "best_of_n_gain_ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
        "grpo4_top_agreement": float(np.mean(agree)) if agree else float("nan"), "grpo4_groups": len(agree),
        "val_ha_quantiles_of_best": dict(zip(["p10", "p50", "p90"], np.quantile(best_val, [.1, .5, .9]).tolist())),
        "frac_best_val_ha_above_0.55": float(np.mean(np.array(best_val) > 0.55)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--skills", required=True, help="write_skills output with --n > 1")
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--targets", type=int, default=8, help="states per set (selection and validation)")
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
    G = {f.fork_id: returns_matrix(f, args.returns).mean(1) for f in forks_all}
    forks = [f for f in forks_all if np.ptp(G[f.fork_id]) > 0]  # states with an unequal-return pair
    fmap = {f.fork_id: f for f in forks_all}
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

    targets_by_src, rows = {}, []
    with open(out / "candidates.jsonl", "w") as fo:
        for s in skills:
            key = s["source_qid"]
            if key not in targets_by_src:  # one target draw per source, shared by its candidates
                rng = random.Random(f"{args.seed}:{key}")
                targets_by_src[key] = pick_targets(forks, half, key, fmap[s["target_fork_id"]].data_source, args.targets, rng)
            rec = {"writer": s["writer"], "source_qid": key, "sample": s.get("sample", 0), "skill": s["skill"]}
            for h, tg in targets_by_src[key].items():
                ds = [delta(f, s["skill"]) for f in tg]
                ha = [state_pair_score(d, G[f.fork_id]) for d, f in zip(ds, tg)]
                cov = [fork_covariance(d, G[f.fork_id]) for d, f in zip(ds, tg)]
                rec[f"ha_{h}"] = float(np.mean([x for x in ha if x is not None]))
                rec[f"cov_{h}"] = float(np.mean(cov))
                rec[f"cov_{h}4"] = float(np.mean(cov[:4]))  # the training reward uses 4 target states
                rec[f"targets_{h}"] = [f.fork_id for f in tg]
            rows.append(rec)
            fo.write(json.dumps(rec) + "\n")
    summary = summarize(rows, seed=args.seed)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
