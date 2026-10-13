"""Control skills for validating the Delta/HA measurement (diagnostic, not a preregistered writer).

Each control writes a skill file in the format of ``write_skills`` so ``score_skills``/``analyze_ha``
consume it unchanged. The controls use the bank's returns or gold answers, i.e. they leak hindsight on
purpose:

  ctrl_answer    "The correct final answer is: <gold>."          (HA should rise if Delta tracks G)
  ctrl_best      "Next, search for exactly: <query of best sibling>"   (HA should rise clearly)
  ctrl_worst     the same with the worst sibling's query          (HA should fall below 0.5)
  ctrl_shuffled  ctrl_answer of a different state                 (HA should stay near 0.5)

  python -m chv.scripts.control_skills --bank banks/dev.jsonl --returns f1 --out_dir eval/dev/controls
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from chv.fork import Fork
from chv.returns import returns_matrix

_QUERY_RE = re.compile(r"<search>(.*?)</search>", re.I | re.S)


def _query(action: str) -> str:
    m = _QUERY_RE.search(action)
    return (m.group(1) if m else action).strip()


def control_skills(forks, kind: str, seed: int = 0):
    answers = {f.fork_id: f"The correct final answer is: {f.state['q']['ground_truth']['target'][0]}." for f in forks}
    ids = [f.fork_id for f in forks]
    perm = list(ids)
    random.Random(seed).shuffle(perm)
    # derangement: each state takes the answer of the next state in a shuffled cycle
    shuffled = dict(zip(perm, perm[1:] + perm[:1]))
    out = {"ctrl_answer": [], "ctrl_best": [], "ctrl_worst": [], "ctrl_shuffled": []}
    for f in forks:
        G = returns_matrix(f, kind).mean(1)
        best, worst = f.siblings[int(np.argmax(G))], f.siblings[int(np.argmin(G))]
        skills = {"ctrl_answer": answers[f.fork_id],
                  "ctrl_best": f"Next, search for exactly: {_query(best.action)}",
                  "ctrl_worst": f"Next, search for exactly: {_query(worst.action)}",
                  "ctrl_shuffled": answers[shuffled[f.fork_id]]}
        for name, skill in skills.items():
            out[name].append({"writer": name, "target_fork_id": f.fork_id, "skill": skill, "parsed": True,
                              "truncated": False, "copied": [], "raw": skill})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--returns", choices=["em", "f1"], default="f1")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in control_skills(forks, args.returns).items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(name, len(rows))


if __name__ == "__main__":
    main()
