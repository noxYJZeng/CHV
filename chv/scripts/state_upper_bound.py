"""Per-state selection upper bound from cached reliability scores (diagnostic, not deployable).

For every (source, selection state) in ``reliability`` output, the source's candidates are ranked by
their score on that state under continuation half A; the chosen candidate's score under the
independent half B is compared with the mean candidate under half B. A positive gain means some
candidates are reliably better *for that particular state*; it uses return labels, so it is an upper
bound on what a state-conditioned selector could achieve, not a method.

Ties under half A are broken by averaging half B over the tied candidates. Intervals are bootstrap
95% CIs over sources (states within a source are not independent of their candidate pool).

  python -m chv.scripts.state_upper_bound eval/diag_reliability/sft/candidates.jsonl ...
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def state_gains(cands: List[Dict], score: str) -> List[float]:
    """Gains (half B of the half-A choice minus mean half B) for every selection state of one source."""
    A = np.array([c[f"{score}_sel_A"] for c in cands], float)  # candidates x states
    B = np.array([c[f"{score}_sel_B"] for c in cands], float)
    gains = []
    for j in range(A.shape[1]):
        a, b = A[:, j], B[:, j]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 2 or np.ptp(a[ok]) == 0:
            continue  # no choice to make on this state
        a, b = a[ok], b[ok]
        gains.append(float(b[a == a.max()].mean() - b.mean()))
    return gains


def upper_bound(rows: List[Dict], score: str, seed: int = 0, B: int = 4000) -> Dict:
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source_qid"]].append(r)
    per_src = [g for g in (state_gains(c, score) for c in by_src.values()) if g]
    means = np.array([np.mean(g) for g in per_src])
    allg = np.concatenate([np.asarray(g) for g in per_src]) if per_src else np.array([])
    rng = np.random.default_rng(seed)
    boot = [np.concatenate([per_src[i] for i in rng.integers(0, len(per_src), len(per_src))]).mean() for _ in range(B)]
    return {"score": score, "n_sources": len(per_src), "n_states": int(allg.size), "gain": float(allg.mean()),
            "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "frac_states_positive": float(np.mean(allg > 0)), "frac_states_negative": float(np.mean(allg < 0)),
            "source_mean_gain_quantiles": dict(zip(["p10", "p50", "p90"], np.quantile(means, [.1, .5, .9]).tolist()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+", help="reliability candidates.jsonl files")
    args = ap.parse_args()
    for path in args.candidates:
        rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
        for score in ("ha", "cov"):
            print(json.dumps({"file": path, **upper_bound(rows, score)}))


if __name__ == "__main__":
    main()
