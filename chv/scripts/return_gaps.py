"""Return-gap distribution of a fork bank (preregistration Sec. 1: "the eligible-state fraction and the return-gap
distribution").

For every state, G is the mean continuation return of each sibling (the HA labels). Reported per bank and return kind:
the fraction of states with at least one unequal-return pair (eligible), the per-state gap max(G) - min(G) over all
states, and the absolute gap |G_a - G_b| over the unequal-return pairs that HA scores, with quantiles and histograms.

  python -m chv.scripts.return_gaps --bank banks/audit.jsonl --returns f1 --out return_gaps_audit_f1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from chv.fork import Fork
from chv.returns import returns_matrix

QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
BINS = np.linspace(0.0, 1.0, 21)


def summary(x: np.ndarray) -> dict:
    hist, _ = np.histogram(x, bins=BINS)
    return {"n": int(x.size), "mean": float(x.mean()) if x.size else None,
            "quantiles": {f"p{int(100 * q)}": float(v) for q, v in zip(QUANTILES, np.quantile(x, QUANTILES))} if x.size else {},
            "hist_counts": hist.tolist()}


def gaps(Gs) -> dict:
    state_gap, pair_gap, eligible = [], [], []
    for G in Gs:
        G = np.asarray(G, float)
        state_gap.append(float(G.max() - G.min()))
        d = np.abs(G[:, None] - G[None, :])[np.triu_indices(G.size, 1)]
        pair_gap.extend(d[d != 0].tolist())  # HA scores exactly the pairs with G_a != G_b
        eligible.append(bool((d != 0).any()))
    return {"n_states": len(Gs), "eligible_fraction": float(np.mean(eligible)),
            "state_gap": summary(np.asarray(state_gap)), "unequal_pair_gap": summary(np.asarray(pair_gap)),
            "bin_edges": BINS.tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--returns", choices=["em", "f1"], default="f1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    report = {"returns": args.returns, **gaps([returns_matrix(f, args.returns).mean(1) for f in forks])}
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
