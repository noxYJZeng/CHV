"""Compare return definitions on a bank: eligible-state fraction and split-half ordering reliability.

  python -m chv.scripts.coverage_report --bank banks/dev.jsonl
Used on the dev bank to decide, before audit evaluation, whether to amend the return from EM to F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from chv.fork import Fork
from chv.ha import split_half_agreement
from chv.returns import RETURN_KINDS, returns_matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    report = {"n_states": len(forks)}
    for kind in RETURN_KINDS:
        mats = [returns_matrix(f, kind) for f in forks]
        G = [m.mean(1) for m in mats]
        half = mats[0].shape[1] // 2
        rel = split_half_agreement(mats, half, np.random.default_rng(args.seed)) if half >= 1 else {}
        report[kind] = {"eligible_fraction": float(np.mean([len(set(np.round(g, 9))) > 1 for g in G])),
                        f"split_half_R{half}": rel}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
