"""Compare recomputed Stage-1 reports with the committed ones (used by chv/reproduce_stage1_analysis.sh).

Numbers must agree within --tol; strings must be equal, except strings that look like file paths (they depend on
where the data lives). Keys present in only one report are differences.

  python -m chv.scripts.compare_reports new.json results/audit_final/primary/report_primary_f1.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, List


def _diff(a: Any, b: Any, path: str, tol: float, out: List[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'new' if k in a else 'committed'}")
            else:
                _diff(a[k], b[k], f"{path}/{k}", tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isclose(a, b, rel_tol=tol, abs_tol=tol) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, str) and isinstance(b, str) and ("/" in a or "/" in b):
        return
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")


def compare(new: Any, committed: Any, tol: float = 1e-9) -> List[str]:
    out: List[str] = []
    _diff(new, committed, "", tol, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new")
    ap.add_argument("committed")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    diffs = compare(json.load(open(args.new)), json.load(open(args.committed)), args.tol)
    if diffs:
        print(f"DIFF {args.committed}")
        for d in diffs[:20]:
            print("   ", d)
        sys.exit(1)
    print(f"same {args.committed}")


if __name__ == "__main__":
    main()
