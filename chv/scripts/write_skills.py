"""Generate one skill (greedy) per paired source episode with a writer (base model + optional LoRA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chv.search_episode import Episode
from chv.writer_prompt import copied_strings, parse_skill, writer_prompt

MAX_SKILL_TOKENS = 192


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", required=True, help="sources JSONL from build_bank --sources_out")
    ap.add_argument("--model", required=True, help="writer base model (the warm start)")
    ap.add_argument("--lora", default=None, help="writer LoRA adapter; omit for the SFT writer")
    ap.add_argument("--name", required=True, help="writer name, e.g. chv_s17 or sft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    from chv.policy_vllm import VLLMPolicy
    from chv.tokens import WRITER_MAX_PROMPT_TOKENS

    rows = [json.loads(l) for l in Path(args.sources).read_text().splitlines()]
    eps = [Episode.from_dict(r["source"]) for r in rows]
    policy = VLLMPolicy(args.model, enable_lora=args.lora is not None)
    outs = policy.generate([writer_prompt(ep) for ep in eps], n=1, temperature=0.0, seed=0, lora_path=args.lora,
                           max_tokens=args.max_new_tokens, max_prompt_tokens=WRITER_MAX_PROMPT_TOKENS)
    tok = policy.tok
    with open(args.out, "w") as f:
        for r, ep, o in zip(rows, eps, outs):
            skill = parse_skill(o[0]) or ""
            ids = tok(skill, add_special_tokens=False)["input_ids"]
            truncated = len(ids) > MAX_SKILL_TOKENS
            if truncated:
                skill = tok.decode(ids[:MAX_SKILL_TOKENS])
            f.write(json.dumps({"writer": args.name, "target_fork_id": r["target_fork_id"], "skill": skill,
                                "parsed": bool(skill), "truncated": truncated,
                                "copied": copied_strings(skill, ep), "raw": o[0]}) + "\n")


if __name__ == "__main__":
    main()
