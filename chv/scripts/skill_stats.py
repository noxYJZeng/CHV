"""Per-writer skill statistics: parse rate, truncation, length, copying of the source episode, gold mentions.

  python -m chv.scripts.skill_stats --sources banks/dev_sources.jsonl --skills a.jsonl b.jsonl --out stats.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from chv.writer_prompt import mentions_gold


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--skills", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gold = {}  # target_fork_id -> gold answers of its paired source (older skill files have no source_qid)
    for line in Path(args.sources).read_text().splitlines():
        r = json.loads(line)
        gold[r["target_fork_id"]] = list(r["source"]["q"]["ground_truth"]["target"])
    rows = defaultdict(list)
    for p in args.skills:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            rows[r["writer"]].append(r)
    rep = {}
    for w, rs in rows.items():
        rep[w] = {"n": len(rs), "parsed": float(np.mean([r["parsed"] for r in rs])),
                  "truncated": float(np.mean([r["truncated"] for r in rs])),
                  "words_mean": float(np.mean([len(r["skill"].split()) for r in rs])),
                  "copied_any": float(np.mean([bool(r["copied"]) for r in rs])),
                  "source_gold_mentioned": float(np.mean([mentions_gold(r["skill"], gold[r["target_fork_id"]]) for r in rs]))}
        if "n_masked" in rs[0]:
            rep[w]["sources_with_masking"] = float(np.mean([r["n_masked"] > 0 for r in rs]))
            rep[w]["masked_per_source"] = float(np.mean([r["n_masked"] for r in rs]))
    text = json.dumps(rep, indent=1)
    print(text)
    Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
