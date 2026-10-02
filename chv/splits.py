"""Disjoint question pools for the R pilot, training, dev and audit banks.

Input is the Search-R1 training parquet produced by
``examples/data_preprocess/preprocess_search_r1_dataset.py`` (merged NQ + HotpotQA train).
The 7 official test sets are never touched here.

Pools (questions, stratified equally across data sources):
  pilot         64   R-pilot states (training distribution, never trained on)
  dev_target   128   dev fork states (tuning + Oct 29 gate)
  dev_source   128   source episodes paired with dev targets
  audit_target 300   preregistered audit fork states
  audit_source 300   source episodes paired with audit targets
  train        rest  writer-training banks and source episodes

Each dev/audit target is paired with a distinct source question of the same data source.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np
import pandas as pd

POOL_SIZES = {"pilot": 64, "dev_target": 128, "dev_source": 128, "audit_target": 300, "audit_source": 300}


def _to_list(x):
    if isinstance(x, np.ndarray):
        return [_to_list(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: _to_list(v) for k, v in x.items()}
    return x


def load_questions(parquet_path: str) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    rows = []
    for i, r in df.iterrows():
        extra = r["extra_info"]
        rows.append({
            "qid": f"{r['data_source']}-{extra.get('index', i)}",
            "question": extra.get("question") or r["env_kwargs"]["question"],
            "ground_truth": _to_list(r["reward_model"]["ground_truth"]),
            "data_source": str(r["data_source"]),
        })
    out = pd.DataFrame(rows)
    if out["qid"].duplicated().any():
        raise ValueError("duplicate question ids in parquet")
    return out


def make_splits(questions: pd.DataFrame, seed: int = 42, sizes: Dict[str, int] = POOL_SIZES) -> Dict:
    rng = np.random.default_rng(seed)
    sources = sorted(questions["data_source"].unique())
    by_src = {s: list(rng.permutation(questions.loc[questions["data_source"] == s, "qid"].to_numpy())) for s in sources}

    pools: Dict[str, List[str]] = {name: [] for name in sizes}
    for name, n in sizes.items():
        per = [n // len(sources) + (1 if i < n % len(sources) else 0) for i in range(len(sources))]
        for s, k in zip(sources, per):
            if len(by_src[s]) < k:
                raise ValueError(f"not enough {s} questions for pool {name}")
            pools[name] += [str(q) for q in by_src[s][:k]]
            by_src[s] = by_src[s][k:]
    pools["train"] = [str(q) for s in sources for q in by_src[s]]

    src_of = dict(zip(questions["qid"], questions["data_source"]))
    pairs = {}
    for split in ("dev", "audit"):
        targets, sources_pool = pools[f"{split}_target"], pools[f"{split}_source"]
        pairing = {}
        for s in sources:
            t_s = [q for q in targets if src_of[q] == s]
            q_s = [q for q in sources_pool if src_of[q] == s]
            if len(t_s) != len(q_s):
                raise ValueError(f"{split}: unequal target/source counts for {s}")
            pairing.update(dict(zip(t_s, rng.permutation(q_s).tolist())))
        pairs[split] = pairing

    all_ids = [q for p in pools.values() for q in p]
    assert len(all_ids) == len(set(all_ids)) == len(questions), "pools must partition the questions"
    return {"seed": seed, "sizes": dict(sizes), "pools": pools, "pairs": pairs}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_parquet", required=True)
    ap.add_argument("--out", required=True, help="output JSON with pools and dev/audit pairings")
    ap.add_argument("--questions_out", help="optional JSONL of all questions (qid, question, ground_truth, data_source)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    qs = load_questions(args.train_parquet)
    splits = make_splits(qs, seed=args.seed)
    with open(args.out, "w") as f:
        json.dump(splits, f)
    if args.questions_out:
        qs.to_json(args.questions_out, orient="records", lines=True)
    counts = {k: len(v) for k, v in splits["pools"].items()}
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
