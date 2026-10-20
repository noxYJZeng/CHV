"""Stage-2 policy training (one condition per run).

  python -m chv.scripts.train_stage2 --condition frozen_chv --model $PI0 \
      --writer_lora runs/writer_chv_s17/update_100 --splits splits.json --questions questions.jsonl \
      --env_step_cap 120000 --out runs/stage2_frozen_chv_s17
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from chv.stage2.trainer import Stage2Config, Stage2Trainer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="warm start pi_0")
    ap.add_argument("--writer_lora", default=None, help="Stage-1 CHV writer adapter (frozen_chv only)")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    ap.add_argument("--actor_lora_r", type=int, default=32)
    ap.add_argument("--pool", default="train", help="training pool in --splits (step 1b: cf_1b_train)")
    ap.add_argument("--out", required=True)
    for f in fields(Stage2Config):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chv.scripts.build_bank import load_pool
    from chv.search_episode import EnvFactory
    from chv.stage2.models import PolicyModel, VLLMSamplers

    cfg = Stage2Config(**{f.name: getattr(args, f.name) for f in fields(Stage2Config)})
    torch.manual_seed(cfg.seed)
    _, questions, _ = load_pool(args.splits, args.questions, args.pool)  # dev/audit/pilot never used for training

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()  # LoRA + checkpointing: activations of long writer prompts
    model = get_peft_model(base, LoraConfig(r=args.actor_lora_r, lora_alpha=2 * args.actor_lora_r,
                                            target_modules="all-linear", task_type="CAUSAL_LM"), adapter_name="actor")
    writer = args.writer_lora if cfg.condition == "frozen_chv" else None
    if writer:
        model.load_adapter(writer, adapter_name="writer", is_trainable=False)
    pm = PolicyModel(model, tok)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vs = VLLMSamplers(args.model, writer, sync_dir=str(out / "actor_sync"), max_lora_rank=max(64, args.actor_lora_r))
    (out / "run.json").write_text(json.dumps({"model": args.model, "writer_lora": writer,
                                              "actor_lora_r": args.actor_lora_r}))
    Stage2Trainer(pm, vs.view, EnvFactory(args.search_url), questions, cfg, str(out), on_update=vs.sync_actor).train()


if __name__ == "__main__":
    main()
