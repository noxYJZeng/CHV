"""Preregistered outcome check: each writer selects a sibling action (the top-Delta sibling, ties averaged);
the independent outcome-continuation bank measures its return. All states are included, also those with
all-tied HA returns. Paired bootstrap differences against a baseline writer, stratified by data source.

  python -m chv.scripts.outcome_check --bank banks/audit.jsonl --deltas deltas.jsonl \
      --writers chv_s17 chv_s29 chv_s43 likelihood_s17 --baseline sft --out outcome.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from chv.scripts.knn_selector import _boot, _matrices, top_action_return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--deltas", required=True)
    ap.add_argument("--writers", nargs="+", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from chv.fork import Fork

    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    D = defaultdict(dict)
    for l in Path(args.deltas).read_text().splitlines():
        r = json.loads(l)
        D[r["writer"]][r["fork_id"]] = np.asarray(r["deltas"], float)
    keys = list(dict.fromkeys(args.writers + [args.baseline]))
    if any(k not in D for k in keys):
        raise SystemExit(f"missing writers: {[k for k in keys if k not in D]}")
    forks = [f for f in forks if all(f.fork_id in D[k] for k in keys)]
    if not all(f.siblings[0].outcome_returns for f in forks):
        raise SystemExit("bank has no outcome continuations")
    strata = [f.data_source for f in forks]
    rng = np.random.default_rng(args.seed)
    report = {"n_states": len(forks)}
    for kind in ("f1", "em"):
        vals = {}
        cover = []
        for f in forks:
            full, _, out = _matrices(f, kind, "outcome")
            cover.append(np.ptp(full.mean(1)) > 0)
            g = out.mean(1)
            for k in keys:
                vals.setdefault(k, []).append(top_action_return(D[k][f.fork_id], g))
            vals.setdefault("_sibling_mean", []).append(float(g.mean()))
        vals = {k: np.asarray(v) for k, v in vals.items()}
        res = {"unequal_return_coverage": float(np.mean(cover)),
               "selected_return": {k: float(v.mean()) for k, v in vals.items()}, "paired_vs_baseline": {}}
        for k in args.writers:
            d = vals[k] - vals[args.baseline]
            res["paired_vs_baseline"][k] = {"diff": float(d.mean()), "ci95": _boot(d, strata, rng, args.B)}
        report[kind] = res
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
