"""Data for chv/CF_PLAN.md: an Actor-dev pool carved from the second-round Actor training pool, and new
confirmation panels from the Search-R1 test questions that the old panels did not use.

  python -m chv.splits_cf --splits splits_v2.json --questions questions.jsonl --out splits_cf.json \
      --test_parquet searchR1/test.parquet --old_panels test_panels.json --confirm_out confirm_panels.json

``cf_actor_dev`` excludes every question a Group-1 Actor run drew (reconstructed from the trainer's own
sampling rule) and is removed from ``train``. All other pools of splits_v2 are copied unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

import numpy as np

CF_DEV_PER_SOURCE = 1000
GROUP1_SEEDS = (17, 29, 43)
GROUP1_UPDATES = 100
GROUP1_QUESTIONS_PER_UPDATE = 64


def stage2_drawn(train_qids: Sequence[str], seeds: Iterable[int] = GROUP1_SEEDS, updates: int = GROUP1_UPDATES,
                 per_update: int = GROUP1_QUESTIONS_PER_UPDATE) -> Set[str]:
    """Question ids drawn by Stage2Trainer.collect: random.Random(seed * 1_000_003 + u).sample(pool, 64)."""
    out: Set[str] = set()
    for seed in seeds:
        for u in range(updates):
            out.update(random.Random(seed * 1_000_003 + u).sample(list(train_qids), min(per_update, len(train_qids))))
    return out


def make_cf_splits(v2: Dict, src_of: Dict[str, str], drawn: Set[str], per_source: int = CF_DEV_PER_SOURCE,
                   seed: int = 2027) -> Dict:
    rng = np.random.default_rng(seed)
    train = list(v2["pools"]["train"])
    free = [q for q in train if q not in drawn]
    dev: List[str] = []
    for s in sorted({src_of[q] for q in free}):
        cand = [q for q in free if src_of[q] == s]
        dev += [str(q) for q in rng.permutation(cand)[:per_source]]
    dev_set = set(dev)
    pools = {k: list(v) for k, v in v2["pools"].items()}
    pools["cf_actor_dev"] = dev
    pools["train"] = [q for q in train if q not in dev_set]
    return {**{k: v for k, v in v2.items() if k != "pools"}, "pools": pools, "cf_seed": seed,
            "cf_excluded_group1_drawn": len(set(train) & drawn)}


def make_l0_confirm(cf: Dict, src_of: Dict[str, str], drawn: Set[str], per_source: int = 500,
                    seed: int = 2028, name: str = "cf_l0_confirm") -> Dict:
    """A new pool ``name`` carved from ``cf['pools']['train']`` (never from the confirmation panels),
    excluding Group-1-drawn questions, and removed from ``train``. Step 1a-L0 uses cf_l0_confirm (seed
    2028); step 1b uses cf_1b_train (1000 per source, seed 2029)."""
    rng = np.random.default_rng(seed)
    train = list(cf["pools"]["train"])
    free = [q for q in train if q not in drawn]
    pool: List[str] = []
    for s in sorted({src_of[q] for q in free} & {"nq", "hotpotqa"}):
        cand = [q for q in free if src_of[q] == s]
        pool += [str(q) for q in rng.permutation(cand)[:per_source]]
    taken = set(pool)
    pools = {k: list(v) for k, v in cf["pools"].items()}
    pools[name] = pool
    pools["train"] = [q for q in train if q not in taken]
    return {**{k: v for k, v in cf.items() if k != "pools"}, "pools": pools, f"{name}_seed": seed}


def make_confirm_panels(test_rows: Dict[str, List[Dict]], old_qids: Set[str], per_source: int = 1000,
                        seed: int = 2027) -> Dict[str, List[Dict]]:
    """``test_rows[source]`` = all test questions (dicts with ``qid``); sources with no unused question are
    left out."""
    rng = np.random.default_rng(seed)
    out = {}
    for s in sorted(test_rows):
        unused = [r for r in test_rows[s] if r["qid"] not in old_qids]
        if not unused:
            continue
        take = sorted(rng.choice(len(unused), size=min(per_source, len(unused)), replace=False).tolist())
        out[s] = [unused[i] for i in take]
    return out


def _all_test_rows(test_parquet: str) -> Dict[str, List[Dict]]:
    import pandas as pd

    from chv.stage2.evaluation import _to_list

    df = pd.read_parquet(test_parquet)
    rows: Dict[str, List[Dict]] = {}
    for src in sorted(df["data_source"].unique()):
        sub = df[df["data_source"] == src]
        for i in range(len(sub)):  # same qid rule as make_test_panels
            r = sub.iloc[i]
            extra = r["extra_info"]
            rows.setdefault(str(src), []).append(
                {"qid": f"{src}-test-{extra.get('index', i)}", "question": extra.get("question"),
                 "ground_truth": _to_list(r["reward_model"]["ground_truth"]), "data_source": str(src)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help="splits_v2.json")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test_parquet", required=True)
    ap.add_argument("--old_panels", required=True)
    ap.add_argument("--confirm_out", required=True)
    args = ap.parse_args()

    from chv.scripts.build_bank import load_pool

    v2 = json.loads(Path(args.splits).read_text())
    _, train_qs, qs = load_pool(args.splits, args.questions, "train")  # Stage2Trainer's question order
    drawn = stage2_drawn([q.qid for q in train_qs])
    cf = make_cf_splits(v2, {k: q.data_source for k, q in qs.items()}, drawn)
    Path(args.out).write_text(json.dumps(cf))

    old = json.loads(Path(args.old_panels).read_text())
    old_qids = {r["qid"] for rows in old.values() for r in rows}
    confirm = make_confirm_panels(_all_test_rows(args.test_parquet), old_qids)
    Path(args.confirm_out).write_text(json.dumps(confirm))
    print(json.dumps({"cf_actor_dev": len(cf["pools"]["cf_actor_dev"]), "train": len(cf["pools"]["train"]),
                      "group1_drawn": len(drawn), "confirm": {k: len(v) for k, v in confirm.items()}}))


if __name__ == "__main__":
    main()
