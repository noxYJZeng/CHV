"""Resumable training state (ICE GPU jobs are capped at 16 hours).

A checkpoint holds one LoRA adapter, the optimizer state and a small JSON state (next update index,
counters). It is written to ``<out>/ckpt.tmp`` and then renamed, so an interrupted save never
replaces the previous checkpoint.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

import torch


def _adapter_file(root: Path, adapter: str) -> Path:
    nested = root / adapter / "adapter_model.safetensors"  # PEFT nests non-"default" adapters
    return nested if nested.exists() else root / "adapter_model.safetensors"


def save_checkpoint(out_dir: str, model, adapter: str, optimizer: torch.optim.Optimizer, state: Dict) -> None:
    out = Path(out_dir)
    tmp, final = out / "ckpt.tmp", out / "ckpt"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp), selected_adapters=[adapter])
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps(state))
    if final.exists():
        old = out / "ckpt.old"
        if old.exists():
            shutil.rmtree(old)
        os.replace(final, old)
        os.replace(tmp, final)
        shutil.rmtree(old)
    else:
        os.replace(tmp, final)


def load_checkpoint(out_dir: str, model, adapter: str, optimizer: torch.optim.Optimizer) -> Optional[Dict]:
    """Restore adapter weights and optimizer state in place; returns the saved state or None."""
    root = Path(out_dir) / "ckpt"
    if not (root / "state.json").exists():
        return None
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(str(_adapter_file(root, adapter)), device=str(next(model.parameters()).device))
    set_peft_model_state_dict(model, weights, adapter_name=adapter)
    optimizer.load_state_dict(torch.load(root / "optimizer.pt", map_location="cpu", weights_only=False))
    return json.loads((root / "state.json").read_text())
