"""Generate skills per paired source episode with a writer (base model + optional LoRA).

Default: one greedy skill per source. ``--n`` > 1 with ``--temperature`` > 0 samples candidates (one row
per sample, with a ``sample`` index); ``--model`` may be any chat model (e.g. a stronger writer).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chv.search_episode import Episode
from chv.writer_prompt import (copied_strings, mask_answers, mentions_gold, no_experience_prompt, parse_skill, state_prompt,
                               writer_prompt)

MAX_SKILL_TOKENS = 192


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", required=True, help="sources JSONL from build_bank --sources_out")
    ap.add_argument("--model", required=True, help="writer base model (the warm start)")
    ap.add_argument("--lora", default=None, help="writer LoRA adapter; omit for the SFT writer")
    ap.add_argument("--name", required=True, help="writer name, e.g. chv_s17 or sft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--n", type=int, default=1, help="skills per source")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N sources (after --data_source)")
    ap.add_argument("--data_source", default=None, help="keep only sources of this type")
    ap.add_argument("--no_experience", action="store_true",
                    help="no source episode: task type only, or with --state_bank the target state only")
    ap.add_argument("--state_bank", default=None,
                    help="bank of the paired targets: condition the writer on the target's visible history")
    ap.add_argument("--mask_answers", action="store_true",
                    help="answer-masked source episodes (gold and agent answers replaced, chv.writer_prompt.mask_answers)")
    args = ap.parse_args()
    if args.n > 1 and args.temperature <= 0:
        raise SystemExit("--n > 1 needs --temperature > 0")

    from chv.policy_vllm import VLLMPolicy
    from chv.tokens import WRITER_MAX_PROMPT_TOKENS

    rows = [json.loads(l) for l in Path(args.sources).read_text().splitlines()]
    if args.data_source:
        rows = [r for r in rows if r["source"]["q"]["data_source"] == args.data_source]
    rows = rows[:args.limit]
    orig = [Episode.from_dict(r["source"]) for r in rows]
    masked = [mask_answers(ep) for ep in orig] if args.mask_answers else [(ep, 0) for ep in orig]
    eps = [m[0] for m in masked]
    policy = VLLMPolicy(args.model, enable_lora=args.lora is not None)
    if args.state_bank:
        from chv.fork import Fork

        forks = {f.fork_id: f for f in (Fork.from_dict(json.loads(l)) for l in Path(args.state_bank).read_text().splitlines())}
        targets = [forks[r["target_fork_id"]] for r in rows]
        prompts = [state_prompt(fk, None if args.no_experience else ep) for fk, ep in zip(targets, eps)]
    else:
        targets = [None] * len(rows)
        prompts = [no_experience_prompt(ep.q.data_source) if args.no_experience else writer_prompt(ep) for ep in eps]
    outs = policy.generate(prompts, n=args.n, temperature=args.temperature, seed=args.seed, lora_path=args.lora,
                           max_tokens=args.max_new_tokens, max_prompt_tokens=WRITER_MAX_PROMPT_TOKENS)
    tok = policy.tok
    with open(args.out, "w") as f:
        for r, ep, (_, n_masked), fk, row in zip(rows, orig, masked, targets, outs):
            for j, raw in enumerate(row):
                skill = parse_skill(raw) or ""
                ids = tok(skill, add_special_tokens=False)["input_ids"]
                truncated = len(ids) > MAX_SKILL_TOKENS
                if truncated:
                    skill = tok.decode(ids[:MAX_SKILL_TOKENS])
                rec = {"writer": args.name, "target_fork_id": r["target_fork_id"], "source_qid": ep.q.qid, "source_type": ep.q.data_source,
                       "skill": skill, "parsed": bool(skill), "truncated": truncated,
                       "copied": [] if args.no_experience else copied_strings(skill, ep), "raw": raw}
                if args.mask_answers:
                    rec["n_masked"] = n_masked
                if fk is not None:
                    rec["mentions_target_gold"] = mentions_gold(skill, fk.state["q"]["ground_truth"]["target"])
                if args.n > 1:
                    rec["sample"] = j
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
