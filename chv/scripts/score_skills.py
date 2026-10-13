"""Compute Delta_s for every sibling of every bank state with the fixed scorer pi_0 (HF, bf16).

Skill-free log-probs are computed once per state and shared by all writers' skill files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--skills", nargs="+", required=True, help="one or more write_skills outputs")
    ap.add_argument("--scorer", required=True, help="path to the frozen warm start pi_0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--all_tokens", action="store_true", help="score every response token, not just the query/answer span")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chv.fork import Fork
    from chv.scorer import DeltaScorer

    tok = AutoTokenizer.from_pretrained(args.scorer)
    model = AutoModelForCausalLM.from_pretrained(args.scorer, torch_dtype=torch.bfloat16, device_map="cuda")
    scorer = DeltaScorer(model, tok, batch_size=args.batch_size, span_only=not args.all_tokens)

    forks = {f.fork_id: f for f in (Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines())}
    base = {}
    with open(args.out, "w") as out:
        for path in args.skills:
            for line in Path(path).read_text().splitlines():
                s = json.loads(line)
                fk = forks[s["target_fork_id"]]
                resps = [sib.response for sib in fk.siblings]
                if fk.fork_id not in base:
                    base[fk.fork_id] = scorer.mean_logprobs([fk.prompt] * len(resps), resps)
                d = scorer.deltas(fk.prompt, resps, s["skill"], base=base[fk.fork_id]) if s["skill"] else np.zeros(len(resps))
                out.write(json.dumps({"writer": s["writer"], "fork_id": fk.fork_id, "deltas": d.tolist()}) + "\n")


if __name__ == "__main__":
    main()
