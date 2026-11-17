"""Validity of pi_0's sibling actions in each audit bank (chv/scale/PLAN.md A3; descriptive, reads no label).

HA compares sibling actions at a decision state; it is only meaningful when those siblings are actions. For every
sibling of every audit state this counts the parsed action type: search, answer or empty (no action parsed), and
responses with a repeated ``</think>`` or an ``"error"`` JSON key (the 8B failure mode).

  python -m chv.scripts.sibling_validity --results results --out results/sibling_validity.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

BANKS = {"1.7B": "banks/audit.jsonl", "4B": "scale_4b/banks/audit.jsonl", "8B": "scale_8b/banks/audit.jsonl"}


def validity(path: Path) -> Dict[str, float]:
    states = n = search = answer = empty = junk = 0
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            states += 1
            for s in d["siblings"]:
                n += 1
                a = (s.get("action") or "").strip()
                r = s.get("response") or ""
                if not a:
                    empty += 1
                elif a.startswith("<search>"):
                    search += 1
                elif a.startswith("<answer>"):
                    answer += 1
                if r.count("</think>") > 1 or '"error"' in r:
                    junk += 1
    return {"states": states, "siblings": n, "search": search / n, "answer": answer / n, "empty": empty / n,
            "think_or_error_json": junk / n}


def build(results: Path) -> Dict[str, Optional[Dict[str, float]]]:
    return {k: (validity(results / p) if (results / p).exists() else None) for k, p in BANKS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/sibling_validity.json")
    args = ap.parse_args()
    out = build(Path(args.results))
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
