"""Train the Stage-1 writer (LoRA on pi_0) with GRPO.

  python -m chv.scripts.train_writer --model $PI0 --bank banks/train.jsonl --episodes banks/train_episodes.jsonl \
      --reward_mode chv --seed 17 --out runs/writer_chv_s17
"""

from __future__ import annotations

import argparse
from dataclasses import fields

from chv.writer_trainer import TrainConfig, WriterTrainer, load_bank, load_episodes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", required=True, help="training fork bank (K=4)")
    ap.add_argument("--episodes", required=True, help="pi_0 episodes of the training questions (source episodes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--generator", choices=["vllm", "hf"], default="vllm", help="skill sampling backend")
    for f in fields(TrainConfig):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                device_map="cuda" if torch.cuda.is_available() else None)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()  # LoRA + checkpointing: activations of long writer prompts
    model = get_peft_model(base, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                            target_modules="all-linear", task_type="CAUSAL_LM"))
    gen_fn = sync = None
    if args.generator == "vllm":
        from chv.policy_vllm import VLLMPolicy
        from chv.tokens import WRITER_MAX_PROMPT_TOKENS

        policy = VLLMPolicy(args.model, enable_lora=True, max_lora_rank=max(16, cfg.lora_r))
        sync_state = {"v": 0, "path": None}

        def sync(m):
            import shutil

            old = sync_state["path"]
            sync_state["v"] += 1
            path = f"{args.out}/writer_sync/v{sync_state['v']}"
            m.save_pretrained(path)
            sync_state["path"] = path
            if old:  # keep one synced copy on disk
                shutil.rmtree(old, ignore_errors=True)

        def gen_fn(prompts, n):
            outs = policy.generate(prompts, n=n, temperature=cfg.temperature, seed=cfg.seed * 1_000 + sync_state["v"],
                                   lora_path=sync_state["path"], lora_id=sync_state["v"],
                                   max_tokens=cfg.max_new_tokens, max_prompt_tokens=WRITER_MAX_PROMPT_TOKENS)
            return [[{"text": t} for t in row] for row in outs]

    WriterTrainer(model, tok, load_bank(args.bank), load_episodes(args.episodes), cfg, args.out,
                  generate_fn=gen_fn, on_update=sync).train()


if __name__ == "__main__":
    main()
