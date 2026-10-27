"""Sanity check of a merged FSDP checkpoint against its initial model (both Hugging Face directories).

  python -m chv.scripts.check_merged --merged RUN/hf_step150 --base ~/scratch/models/Qwen3-1.7B --out merge_check.json

Pass requires: the same tensor names (a tied lm_head may be absent on one side), shapes and floating dtype; every
tensor finite; at least ``--min_changed`` of the tensors different from the base (full fine-tuning moved them); and
the largest relative change (||merged - base|| / ||base|| per tensor) below ``--max_rel`` (a wrong shard order or a
mix-up of tensors gives changes of order 1). Exits 1 on failure.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict


def load(d) -> Dict:
    from pathlib import Path

    from safetensors.torch import load_file

    out = {}
    for p in sorted(Path(d).glob("*.safetensors")):
        out.update(load_file(str(p)))
    if not out:
        raise SystemExit(f"no safetensors in {d}")
    return out


def compare(merged: Dict, base: Dict, min_changed: float = 0.5, max_rel: float = 0.05) -> Dict:
    import torch

    tied = {"lm_head.weight"}
    km, kb = set(merged) - tied, set(base) - tied
    rep = {"missing": sorted(kb - km), "extra": sorted(km - kb), "shape_mismatch": [], "nonfinite": [],
           "changed": 0, "total": len(km & kb), "max_rel": 0.0, "max_rel_name": None}
    for k in sorted(km & kb):
        a, b = merged[k], base[k]
        if a.shape != b.shape or a.dtype.is_floating_point != b.dtype.is_floating_point:
            rep["shape_mismatch"].append(k)
            continue
        a32, b32 = a.float(), b.float()
        if not torch.isfinite(a32).all():
            rep["nonfinite"].append(k)
        if not torch.equal(a32, b32):
            rep["changed"] += 1
        rel = float((a32 - b32).norm() / (b32.norm() + 1e-12))
        if rel > rep["max_rel"]:
            rep["max_rel"], rep["max_rel_name"] = rel, k
    rep["changed_share"] = rep["changed"] / max(1, rep["total"])
    rep["pass"] = (not rep["missing"] and not rep["extra"] and not rep["shape_mismatch"] and not rep["nonfinite"]
                   and rep["changed_share"] >= min_changed and rep["max_rel"] < max_rel)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--min_changed", type=float, default=0.5)
    ap.add_argument("--max_rel", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = compare(load(args.merged), load(args.base), args.min_changed, args.max_rel)
    rep.update({"merged": args.merged, "base": args.base})
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("pass", "total", "changed", "changed_share", "max_rel", "max_rel_name",
                                          "missing", "extra", "shape_mismatch", "nonfinite")}, indent=1))
    raise SystemExit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
