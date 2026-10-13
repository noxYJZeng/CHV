"""HA per writer, preregistered Delta_HA bootstrap and decision.

  python -m chv.scripts.analyze_ha --bank banks/audit.jsonl --deltas deltas/audit.jsonl \
      --chv chv_s17 chv_s29 chv_s43 --baseline sft --reliability_ok
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from chv.fork import Fork
from chv.ha import bootstrap_delta_ha, decide, hindsight_alignment, interval
from chv.returns import returns_matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--deltas", required=True)
    ap.add_argument("--chv", nargs="+", required=True)
    ap.add_argument("--baseline", default="sft")
    ap.add_argument("--extra", nargs="*", default=[], help="other writers to report (e.g. likelihood_s17)")
    ap.add_argument("--reliability_ok", action="store_true", help="audit split-half reliability met (from r_pilot)")
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--returns", choices=["em", "f1"], default="em", help="em is preregistered; f1 only by amendment")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    by_writer = defaultdict(dict)
    for line in Path(args.deltas).read_text().splitlines():
        d = json.loads(line)
        by_writer[d["writer"]][d["fork_id"]] = d["deltas"]
    missing = [k for k in args.chv + [args.baseline] if k not in by_writer]
    if missing:
        raise SystemExit(f"missing writers in deltas file: {missing}")
    extra = [k for k in args.extra if k in by_writer]
    keys = args.chv + [args.baseline] + extra
    ids = [f.fork_id for f in forks if all(f.fork_id in by_writer[k] for k in keys)]
    fmap = {f.fork_id: f for f in forks}
    returns = [returns_matrix(fmap[i], args.returns) for i in ids]
    Gs = [m.mean(1) for m in returns]
    deltas = {k: [by_writer[k][i] for i in ids] for k in keys}

    report = {"returns": args.returns, "n_states": len(ids), "ha": {}}
    for k in keys:
        r = hindsight_alignment(deltas[k], Gs)
        report["ha"][k] = {"ha": r.ha, "eligible_fraction": r.eligible_fraction}
    gaps = [float(np.max(g) - np.min(g)) for g in Gs]
    report["return_gap_quantiles"] = dict(zip(["p10", "p50", "p90"], np.quantile(gaps, [0.1, 0.5, 0.9]).tolist()))

    boot = bootstrap_delta_ha(returns, deltas, [fmap[i].data_source for i in ids], args.chv, args.baseline,
                              B=args.B, seed=args.seed)
    report.update({"delta_ha": boot["delta_ha"], "per_seed_diff": boot["per_seed_diff"],
                   "ci95": interval(boot["draws"], 0.95), "ci90": interval(boot["draws"], 0.90),
                   "decision": decide(boot, reliability_ok=args.reliability_ok)})
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
