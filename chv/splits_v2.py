"""Question pools for the second round (chv/ACTOR_PLAN.md), carved from the unused part of the v1 train pool.

Every question id that appears in an earlier artifact (fork banks, source episodes, warm-start
annotations; passed as ``--used`` files and matched as ``"qid": "..."`` strings), and the first
``--exclude_prefix`` ids of the v1 train pool (earlier jobs took prefixes of it), are removed first. The
rest of the v1 train pool is shuffled per data source (seed 2026) and split, equally across sources:

  v2_dev             600   state-layer development (exploration allowed)
  v2_confirm        1200   state-layer confirmation (opened once)
  v2_writer_train   2000   CHV-A / CHV-B writer training banks and source episodes
  v2_reserve        1000   top-up for rare later-turn states (allocated to dev/confirm/train by a fixed rule)
  train             rest   Actor training (all Stage-2 runs of the second round)

v1 pools (pilot, dev, audit) are kept unchanged, so v1 artifacts remain valid and are never reused.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Set

import numpy as np

V2_SIZES = {"v2_dev": 600, "v2_confirm": 1200, "v2_writer_train": 2000, "v2_reserve": 1000}
QID_RE = re.compile(r'"qid":\s*"([^"]+)"')


def used_qids(paths: Iterable[str]) -> Set[str]:
    out: Set[str] = set()
    for p in paths:
        with open(p) as f:
            for line in f:
                out.update(QID_RE.findall(line))
    return out


def make_splits_v2(v1: Dict, src_of: Dict[str, str], used: Set[str], seed: int = 2026,
                   sizes: Dict[str, int] = V2_SIZES) -> Dict:
    rng = np.random.default_rng(seed)
    free = [q for q in v1["pools"]["train"] if q not in used]
    sources = sorted({src_of[q] for q in free})
    by_src = {s: list(rng.permutation([q for q in free if src_of[q] == s])) for s in sources}
    pools: Dict[str, List[str]] = {k: list(v) for k, v in v1["pools"].items() if k != "train"}
    for name, n in sizes.items():
        per = [n // len(sources) + (1 if i < n % len(sources) else 0) for i in range(len(sources))]
        pools[name] = []
        for s, k in zip(sources, per):
            if len(by_src[s]) < k:
                raise ValueError(f"not enough {s} questions for pool {name}")
            pools[name] += [str(q) for q in by_src[s][:k]]
            by_src[s] = by_src[s][k:]
    pools["train"] = [str(q) for s in sources for q in by_src[s]]
    removed = sorted(set(v1["pools"]["train"]) & used)
    all_ids = [q for p in pools.values() for q in p]
    assert len(all_ids) == len(set(all_ids)), "pools must be disjoint"
    assert set(all_ids) | set(removed) == {q for p in v1["pools"].values() for q in p}
    return {"seed": seed, "v1_seed": v1["seed"], "sizes": dict(sizes), "pools": pools, "pairs": v1["pairs"],
            "removed_used_train_qids": removed}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help="v1 splits.json")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--used", nargs="+", required=True, help="files whose qids must not enter v2 pools")
    ap.add_argument("--exclude_prefix", type=int, default=4000,
                    help="also drop the first N v1 train-pool ids (earlier jobs took pool prefixes)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    v1 = json.loads(Path(args.splits).read_text())
    src_of = {}
    for line in Path(args.questions).read_text().splitlines():
        d = json.loads(line)
        src_of[d["qid"]] = d["data_source"]
    used = used_qids(args.used) | set(v1["pools"]["train"][:args.exclude_prefix])
    v2 = make_splits_v2(v1, src_of, used)
    Path(args.out).write_text(json.dumps(v2))
    print(json.dumps({"pools": {k: len(v) for k, v in v2["pools"].items()},
                      "removed_used_train_qids": len(v2["removed_used_train_qids"])}))


if __name__ == "__main__":
    main()
