"""Training parquet for the SEED-schedule GRPO baseline with the sealed pools removed.

  python -m chv.scripts.make_train_manifest --train_parquet $DATA/searchR1/train.parquet \
      --splits $DATA/chv/splits_v2.json --exclude v2_confirm --questions $DATA/chv/questions.jsonl \
      --expect_excluded 1200 --expect_output 168415 --out $DATA/chv/train_manifests/minus_v2_confirm

SEED trains on the whole Search-R1 train.parquet. v2_confirm (1,200 questions carved from the same file) is
sealed, so it is removed; every other row is kept in its original order. Question ids are ``<data_source>-<row>``
(row of train.parquet). Every excluded id must be listed in questions.jsonl (built from train.parquet when the pools
were drawn) with the same data source, and both that record and the parquet row must carry the same question text;
any missing id or mismatch is an error. --expect_excluded / --expect_output fail the run on any other count.
Writes ``train.parquet`` and ``manifest.json`` (input / output / questions / splits sha256, counts per source and
per excluded pool, the excluded ids). A later confirmation set must come from questions outside this training file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def excluded_rows(df, pools: Dict[str, List[str]], names: List[str], questions: Dict[str, Dict]) -> Dict[str, List[int]]:
    """Row indices per excluded pool. ``questions``: qid -> {"question", "data_source"} from questions.jsonl.
    Raises if an id is missing from ``questions`` or does not match its parquet row in source or text."""
    out = {}
    for name in names:
        if name not in pools:
            raise ValueError(f"pool {name} not in splits")
        rows = []
        for qid in pools[name]:
            if qid not in questions:
                raise ValueError(f"{name}: {qid} is not in questions.jsonl")
            src, row = qid.rsplit("-", 1)
            row = int(row)
            q = questions[qid]
            if q.get("data_source") != src:
                raise ValueError(f"{name}: {qid} has data source {q.get('data_source')} in questions.jsonl")
            if row >= len(df) or df["data_source"].iloc[row] != src:
                raise ValueError(f"{name}: {qid} does not match row {row}")
            if df["extra_info"].iloc[row]["question"] != q["question"]:
                raise ValueError(f"{name}: question text of {qid} differs from row {row}")
            rows.append(row)
        if len(set(rows)) != len(rows):
            raise ValueError(f"{name}: duplicate ids")
        out[name] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_parquet", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--exclude", nargs="+", default=["v2_confirm"])
    ap.add_argument("--questions", required=True, help="questions.jsonl (qid, question, data_source)")
    ap.add_argument("--expect_excluded", type=int, default=None)
    ap.add_argument("--expect_output", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pandas as pd

    df = pd.read_parquet(args.train_parquet)
    pools = json.load(open(args.splits))["pools"]
    questions = {}
    for line in open(args.questions):
        d = json.loads(line)
        questions[d["qid"]] = {"question": d["question"], "data_source": d.get("data_source")}
    ex = excluded_rows(df, pools, args.exclude, questions)
    drop = sorted({r for rows in ex.values() for r in rows})
    keep = df.drop(index=df.index[drop])
    if args.expect_excluded is not None and len(drop) != args.expect_excluded:
        raise SystemExit(f"excluded {len(drop)} rows, expected {args.expect_excluded}")
    if args.expect_output is not None and len(keep) != args.expect_output:
        raise SystemExit(f"{len(keep)} output rows, expected {args.expect_output}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep.to_parquet(out / "train.parquet")
    man = {"input": str(args.train_parquet), "input_sha256": sha256(args.train_parquet), "n_input": len(df),
           "excluded_pools": {k: len(v) for k, v in ex.items()}, "n_excluded": len(drop), "n_output": len(keep),
           "n_output_per_source": keep["data_source"].value_counts().to_dict(),
           "output_sha256": sha256(out / "train.parquet"), "questions": str(args.questions),
           "questions_sha256": sha256(args.questions), "splits": str(args.splits), "splits_sha256": sha256(args.splits),
           "excluded_ids": {k: pools[k] for k in args.exclude}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "excluded_ids"}, indent=1))


if __name__ == "__main__":
    main()
