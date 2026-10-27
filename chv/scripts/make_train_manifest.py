"""Training parquet for the SEED-schedule GRPO baseline with the sealed pools removed.

  python -m chv.scripts.make_train_manifest --train_parquet $DATA/searchR1/train.parquet \
      --splits $DATA/chv/splits_v2.json --exclude v2_confirm --out $DATA/chv/train_manifests/minus_v2_confirm

SEED trains on the whole Search-R1 train.parquet. v2_confirm (1,200 questions carved from the same file) is
sealed, so it is removed; every other row is kept in its original order. Question ids are ``<data_source>-<row>``
(row of train.parquet); each excluded id is checked against the row's data source and question text before it is
removed. Writes ``train.parquet`` and ``manifest.json`` (input/output sha256, counts per source and per excluded
pool, the excluded ids). A later confirmation set must come from questions outside this training file.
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


def excluded_rows(df, pools: Dict[str, List[str]], names: List[str], questions: Dict[str, str]) -> Dict[str, List[int]]:
    """Row indices per excluded pool; raises if an id does not match its row."""
    out = {}
    for name in names:
        rows = []
        for qid in pools[name]:
            src, row = qid.rsplit("-", 1)
            row = int(row)
            if row >= len(df) or df["data_source"].iloc[row] != src:
                raise ValueError(f"{name}: {qid} does not match row {row}")
            if qid in questions and df["extra_info"].iloc[row]["question"] != questions[qid]:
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
    ap.add_argument("--questions", default=None, help="questions.jsonl (qid, question) for the text check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pandas as pd

    df = pd.read_parquet(args.train_parquet)
    pools = json.load(open(args.splits))["pools"]
    questions = {}
    if args.questions:
        for line in open(args.questions):
            d = json.loads(line)
            questions[d["qid"]] = d["question"]
    ex = excluded_rows(df, pools, args.exclude, questions)
    drop = sorted({r for rows in ex.values() for r in rows})
    keep = df.drop(index=df.index[drop])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep.to_parquet(out / "train.parquet")
    man = {"input": str(args.train_parquet), "input_sha256": sha256(args.train_parquet), "n_input": len(df),
           "excluded_pools": {k: len(v) for k, v in ex.items()}, "n_excluded": len(drop), "n_output": len(keep),
           "n_output_per_source": keep["data_source"].value_counts().to_dict(),
           "output_sha256": sha256(out / "train.parquet"), "text_checked": bool(questions),
           "excluded_ids": {k: pools[k] for k in args.exclude}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "excluded_ids"}, indent=1))


if __name__ == "__main__":
    main()
