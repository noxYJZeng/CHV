"""Choose R from the pilot bank (smallest R in {4, 8, 16} with split-half agreement >= 0.8 and
coverage >= 0.5; otherwise 16 flagged as unreliable). Requires >= 32 continuations per sibling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chv.fork import Fork
from chv.ha import choose_R


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    res = choose_R([f.returns_matrix() for f in forks], seed=args.seed)
    text = json.dumps({"n_states": len(forks), **res}, indent=1, default=float)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
