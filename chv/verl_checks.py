"""Engineering checks for full-parameter verl training (enabled only by environment variables).

``sync_check`` runs inside ``FSDPVLLMShardingManager.__enter__`` right after the actor weights were loaded into
vLLM (TRAIN_SYNC_CHECK_DIR set). Per call and rank it appends one JSON line with
  - ``changed`` / ``total``: actor tensors whose local shard differs from the previous sync (full fine-tuning
    moves every tensor; LoRA or a frozen module would leave most unchanged);
  - ``probes``: a few tensors gathered in full and compared with vLLM's copy after the bf16 cast
    (``max_abs_diff`` 0 means vLLM serves exactly the actor weights), and whether vLLM's copy changed since
    the previous sync.
``chv/scripts/grpo_acceptance.py`` reads these lines.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

_STATE: Dict[str, object] = {"call": 0, "prev": None, "prev_vllm": None}


def probe_pairs(names, n_layers: int) -> List[Tuple[str, List[str]]]:
    """(vLLM parameter name, [HF names concatenated along dim 0]) for the probed tensors present in ``names``."""
    last, mid = n_layers - 1, n_layers // 2
    cand = [("model.embed_tokens.weight", ["model.embed_tokens.weight"]),
            ("model.norm.weight", ["model.norm.weight"]),
            ("model.layers.0.self_attn.qkv_proj.weight",
             [f"model.layers.0.self_attn.{p}_proj.weight" for p in ("q", "k", "v")]),
            ("model.layers.0.self_attn.q_norm.weight", ["model.layers.0.self_attn.q_norm.weight"]),
            (f"model.layers.{mid}.self_attn.o_proj.weight", [f"model.layers.{mid}.self_attn.o_proj.weight"]),
            (f"model.layers.{mid}.mlp.down_proj.weight", [f"model.layers.{mid}.mlp.down_proj.weight"]),
            (f"model.layers.{last}.mlp.gate_up_proj.weight",
             [f"model.layers.{last}.mlp.{p}_proj.weight" for p in ("gate", "up")])]
    names = set(names)
    return [(v, hf) for v, hf in cand if all(h in names for h in hf)]


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _full(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def checksums(params) -> Dict[str, Tuple[float, float]]:
    out = {}
    for k, v in params.items():
        x = _local(v).detach().double()
        out[k] = (float(x.sum()), float((x * x).sum()))
    return out


def count_changed(prev: Optional[Dict], cur: Dict) -> Optional[int]:
    if prev is None:
        return None
    return sum(1 for k, v in cur.items() if prev.get(k) != v)


def sync_check(params, vllm_model, out_dir: str, rank: int) -> Dict:
    import torch

    _STATE["call"] = int(_STATE["call"]) + 1
    cur = checksums(params)
    rec = {"call": _STATE["call"], "rank": rank, "total": len(cur), "changed": count_changed(_STATE["prev"], cur)}
    if rec["changed"] not in (None, 0, len(cur)):  # partly changed: name the unchanged tensors (first 20)
        rec["unchanged"] = [k for k, v in cur.items() if _STATE["prev"].get(k) == v][:20]
    _STATE["prev"] = cur

    vparams = dict(vllm_model.named_parameters())
    n_layers = 1 + max(int(k.split(".")[2]) for k in params if k.startswith("model.layers."))
    probes, vsums = [], {}
    for vname, hf in probe_pairs(params.keys(), n_layers):
        full = torch.cat([_full(params[h]).detach() for h in hf], dim=0)  # collective: every rank runs the same list
        if vname not in vparams:
            probes.append({"name": vname, "missing_in_vllm": True})
            continue
        vt = vparams[vname].detach()
        ref = full.to(device=vt.device, dtype=vt.dtype)
        vs = float(vt.double().sum())
        vsums[vname] = vs
        prev = (_STATE["prev_vllm"] or {}).get(vname)
        probes.append({"name": vname, "shape_equal": list(vt.shape) == list(ref.shape),
                       "max_abs_diff": float((vt.float() - ref.float()).abs().max()) if vt.shape == ref.shape else None,
                       "vllm_changed": None if prev is None else prev != vs})
    _STATE["prev_vllm"] = vsums
    rec["probes"] = probes
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"sync_rank{rank}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec
