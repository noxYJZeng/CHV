"""Source-dependence controls derived from an existing skill file (diagnostic, fixed before scoring).

  shuffled  each target gets the skill written for a different source of the same data source
            (a seeded derangement within nq / within hotpotqa)
  fixed     one generic skill for every target, fixed in advance (FIXED_GENERIC_SKILL)

  python -m chv.scripts.derived_skills --bank banks/dev.jsonl --skills diag/strong.jsonl --name strong --out_dir diag
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

# Fixed on 2026-10-13 before any score of this condition was seen; modeled on the style of the 8B
# writer's generic skills. Do not tune.
FIXED_GENERIC_SKILL = ("Identify the key entity and the exact attribute the question asks for, search for them with a "
                       "specific query, and answer only with information stated in the retrieved documents.")


def shuffled_within_type(rows, types, seed: int = 0):
    """rows: skill records; types: target_fork_id -> data source. Returns rows with skills deranged per type."""
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[types[r["target_fork_id"]]].append(i)
    out = [dict(r) for r in rows]
    rng = random.Random(seed)
    for idx in by.values():
        perm = list(idx)
        rng.shuffle(perm)
        for a, b in zip(perm, perm[1:] + perm[:1]):  # cycle: no row keeps its own skill (if > 1 row)
            out[a]["skill"], out[a]["raw"] = rows[b]["skill"], rows[b]["raw"]
            out[a]["shuffled_from"] = rows[b]["target_fork_id"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--skills", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    types = {json.loads(l)["fork_id"]: json.loads(l)["data_source"] for l in Path(args.bank).read_text().splitlines()}
    rows = [json.loads(l) for l in Path(args.skills).read_text().splitlines()]
    out = Path(args.out_dir)
    sh = [{**r, "writer": f"{args.name}_shuffled"} for r in shuffled_within_type(rows, types, args.seed)]
    fx = [{**r, "writer": "fixed_generic", "skill": FIXED_GENERIC_SKILL, "raw": FIXED_GENERIC_SKILL, "copied": []} for r in rows]
    (out / f"{args.name}_shuffled.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sh))
    (out / "fixed_generic.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fx))


if __name__ == "__main__":
    main()
