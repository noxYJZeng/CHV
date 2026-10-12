"""Warm-start SFT data for pi_0: base-model episodes annotated with *our* writer prompt.

Mirrors SEED's search SFT pipeline (base-policy rollouts, an external analyzer at temperature 0,
parquet with ``prompt``/``response`` columns for scripts/sft/_common/trainer.sh), but uses
``chv.writer_prompt`` so that the warm start, writer training and evaluation share one prompt.

Questions come from the train pool *after* the first ``--skip`` (default 640, the training bank),
so warm-start questions never overlap the training bank, dev or audit pools.
Annotations that fail to parse or copy answers/question entities are dropped (and counted).

The annotator is any OpenAI-compatible endpoint: OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

from chv.search_episode import Episode
from chv.writer_prompt import copied_strings, parse_skill, writer_prompt


def openai_annotator(base_url: str, api_key: str, model: str, timeout: int = 300,
                     no_thinking: bool = False) -> Callable[[str], str]:
    """``no_thinking`` sends ``chat_template_kwargs`` (vLLM OpenAI server) to disable Qwen3 thinking."""
    import requests

    def call(prompt: str) -> str:
        body = {"model": model, "temperature": 0.0, "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}]}
        if no_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        r = requests.post(f"{base_url.rstrip('/')}/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {api_key}"}, json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    return call


def annotate(episodes: List[Episode], annotator: Callable[[str], str], workers: int = 16) -> List[Dict]:
    def one(ep: Episode) -> Dict:
        prompt = writer_prompt(ep)
        try:
            raw, err = annotator(prompt), None
        except Exception as e:  # keep going; failures are counted
            raw, err = "", str(e)
        skill = parse_skill(raw)
        copied = copied_strings(skill, ep) if skill else []
        return {"qid": ep.q.qid, "data_source": ep.q.data_source, "success": (ep.reward or 0) >= 1.0,
                "prompt": prompt, "skill": skill, "copied": copied, "raw": raw, "error": err,
                "keep": bool(skill) and not copied}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, episodes))


def export(records: List[Dict], out_dir: Path, val_ratio: float, seed: int) -> Dict:
    import pandas as pd

    kept = [r for r in records if r["keep"]]
    rows = [{"prompt": r["prompt"], "response": json.dumps({"episode_skill": r["skill"]}, ensure_ascii=False),
             "task_id": r["qid"], "data_source": r["data_source"], "source_success": r["success"]} for r in kept]
    random.Random(seed).shuffle(rows)
    n_val = max(1, int(round(len(rows) * val_ratio))) if rows else 0
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows[n_val:]).to_parquet(out_dir / "sft_episode_skill_train.parquet", index=False)
    pd.DataFrame(rows[:n_val]).to_parquet(out_dir / "sft_episode_skill_val.parquet", index=False)
    with (out_dir / "annotations.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    stats = {"episodes": len(records), "kept": len(kept), "train": len(rows) - n_val, "val": n_val,
             "parse_fail": sum(not r["skill"] for r in records), "copied": sum(bool(r["copied"]) for r in records),
             "success_rate": sum(r["success"] for r in records) / max(1, len(records))}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--base_model", required=True, help="e.g. Qwen/Qwen3-1.7B")
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    ap.add_argument("--skip", type=int, default=640, help="train-pool questions reserved for the training bank")
    ap.add_argument("--n_questions", type=int, default=128)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.4, help="SEED's SFT rollout temperature")
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16, help="concurrent annotation requests")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.build_bank import load_pool
    from chv.search_episode import EnvFactory, new_episode, run_episodes

    _, pool, _ = load_pool(args.splits, args.questions, "train")
    qs = pool[args.skip:args.skip + args.n_questions]
    policy = VLLMPolicy(args.base_model)
    eps = run_episodes([new_episode(q) for q in qs for _ in range(args.rollouts)], policy,
                       EnvFactory(args.search_url), temperature=args.temperature, seed=args.seed)
    ann = openai_annotator(os.environ["OPENAI_BASE_URL"], os.environ.get("OPENAI_API_KEY", "EMPTY"),
                           os.environ["OPENAI_MODEL"], no_thinking=os.environ.get("CHV_ANNOTATOR_NO_THINK") == "1")
    print(json.dumps(export(annotate(eps, ann, workers=args.workers), Path(args.out_dir), args.val_ratio, args.seed)))


if __name__ == "__main__":
    main()
