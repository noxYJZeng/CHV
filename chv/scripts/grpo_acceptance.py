"""Engineering acceptance of the full-parameter GRPO trainer (reads the outputs of chv/ice/grpo_accept.sbatch).

  python -m chv.scripts.grpo_acceptance --a RUN_A --b RUN_B --slurm_log slurm-...out --out acceptance.json

Run A was stopped after step 2 and resumed to step 4; run B ran steps 1-4 uninterrupted with the same arguments.
Every check must pass before a real run is submitted:
  steps          A logged steps 1,2,3,4 once each (resume continued at 3), B logged 1..4
  data_cursor    A and B trained on the same 128 questions at every step; the four batches are disjoint
  lr_schedule    A and B have the same lr at every step, and the warmup is visible (lr step 1 < lr step 3)
  gradients      grad_norm > 0 at every step
  ckpt_restore   per rank, the state printed when A saved step 2 equals the state printed when A' loaded it
                 (optimizer state count / step / second moment, scheduler epoch, lr, first weight shard, CUDA RNG)
  full_params    after every update with lr > 0, every actor tensor changed at the next sync (changed == total), and
                 no sync saw only part of the tensors change (the first update has lr 0 under linear warmup)
  vllm_sync      after every sync, vLLM's probed tensors equal the actor's bf16 weights (max abs diff 0), and the
                 probed matrices changed in vLLM after each update
  guard_refusal  the job with a changed argument was refused before training
  run_exit_codes the four runs exited 0, 0, 0 and 1 (the refused one), and the merge step 0
  merge          B's step-4 checkpoint merged; check_merged passed; the merged model evaluated 21 smoke questions
The sync checks require records from all 4 ranks, every record with a non-zero tensor count and all probes in
REQUIRED_PROBES. The process exits 1 unless every check passes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Dict, List

RESTORE_KEYS = ("optim_states", "optim_step_min", "optim_step_max", "exp_avg_sq_first", "sched_last_epoch", "lr",
                "param_sum_first", "cuda_rng_sum")
MATRIX_PROBES = ("qkv_proj", "o_proj", "down_proj", "gate_up_proj", "embed_tokens")
N_RANKS = 4
# every sync record must carry all of these (chv/verl_checks.py probe_pairs for Qwen3-1.7B, 28 layers)
REQUIRED_PROBES = ("model.embed_tokens.weight", "model.norm.weight", "model.layers.0.self_attn.qkv_proj.weight",
                   "model.layers.0.self_attn.q_norm.weight", "model.layers.14.self_attn.o_proj.weight",
                   "model.layers.14.mlp.down_proj.weight", "model.layers.27.mlp.gate_up_proj.weight")
# expected "=== <run> rc=<code>" lines of chv/ice/grpo_accept.sbatch, in order
EXPECTED_RUNS = [("a", 0), ("a", 0), ("b", 0), ("a", 1), ("merge", 0)]


def _jl(path) -> List[Dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def tagged_lines(log_text: str, tag: str) -> List[Dict]:
    out = []
    for line in log_text.splitlines():
        i = line.find(f"[{tag}] ")
        if i >= 0:
            out.append(json.loads(line[i + len(tag) + 3:].strip()))
    return out


def sync_segments(records: List[Dict]) -> List[List[Dict]]:
    """Split one rank's sync records into processes (``call`` restarts at 1)."""
    segs: List[List[Dict]] = []
    for r in records:
        if r["call"] == 1 or not segs:
            segs.append([])
        segs[-1].append(r)
    return segs


def check_sync(sync_dir: str, full_per_process: List[int]) -> Dict:
    """``full_per_process``: expected number of syncs where every tensor changed, per process (one per update
    with lr > 0 that is followed by another rollout in the same process)."""
    files = sorted(glob.glob(os.path.join(sync_dir, "sync_rank*.jsonl")))
    ok = len(files) == N_RANKS
    res = {"ranks": len(files), "full_params": ok, "vllm_sync": ok,
           "detail": [] if ok else [f"{sync_dir}: {len(files)} rank files, expected {N_RANKS}"]}
    for f in files:
        recs = _jl(f)
        for r in recs:
            names = {p["name"] for p in r.get("probes", [])}
            if not r.get("total") or not set(REQUIRED_PROBES) <= names:
                res["full_params"] = res["vllm_sync"] = False
                res["detail"].append(f"{os.path.basename(f)} call {r.get('call')}: total={r.get('total')}, "
                                     f"missing probes {sorted(set(REQUIRED_PROBES) - names)}")
        segs = sync_segments(recs)
        if not segs:
            res["full_params"] = res["vllm_sync"] = False
            res["detail"].append(f"{os.path.basename(f)}: no sync records")
        if len(segs) != len(full_per_process):
            res["full_params"] = res["vllm_sync"] = False
            res["detail"].append(f"{os.path.basename(f)}: {len(segs)} processes, expected {len(full_per_process)}")
            continue
        for seg, n_full in zip(segs, full_per_process):
            full = [r for r in seg if r["changed"] is not None and r["changed"] == r["total"]]
            partial = [r for r in seg if r["changed"] not in (None, 0, r["total"])]
            if len(full) != n_full or partial:
                res["full_params"] = False
                res["detail"].append(f"{os.path.basename(f)}: {len(full)} full-change syncs (expected {n_full}), "
                                     f"{len(partial)} partial")
            for r in seg:
                for p in r["probes"]:
                    if p.get("missing_in_vllm") or not p["shape_equal"] or p["max_abs_diff"] != 0.0:
                        res["vllm_sync"] = False
                        res["detail"].append(f"{os.path.basename(f)} call {r['call']}: {p}")
            for r in full:
                for p in r["probes"]:
                    if any(m in p["name"] for m in MATRIX_PROBES) and p.get("vllm_changed") is not True:
                        res["vllm_sync"] = False
                        res["detail"].append(f"{os.path.basename(f)} call {r['call']}: vLLM copy unchanged: {p['name']}")
    return res


def analyze(a_dir: str, b_dir: str, slurm_text: str) -> Dict:
    checks: Dict[str, Dict] = {}
    la, lb = _jl(os.path.join(a_dir, "step_log.jsonl")), _jl(os.path.join(b_dir, "step_log.jsonl"))
    sa, sb = [r["step"] for r in la], [r["step"] for r in lb]
    checks["steps"] = {"pass": sa == [1, 2, 3, 4] and sb == [1, 2, 3, 4], "a": sa, "b": sb}

    qa = {r["step"]: r["questions"] for r in la}
    qb = {r["step"]: r["questions"] for r in lb}
    same = all(qa.get(s) is not None and qa.get(s) == qb.get(s) for s in (1, 2, 3, 4))
    allq = [q for s in (1, 2, 3, 4) for q in (qa.get(s) or [])]
    checks["data_cursor"] = {"pass": same and len(allq) == 4 * 128 and len(set(allq)) == len(allq),
                             "same_questions_per_step": same, "n": len(allq), "distinct": len(set(allq))}

    lra = {r["step"]: r.get("actor/lr") for r in la}
    lrb = {r["step"]: r.get("actor/lr") for r in lb}
    eq = all(lra.get(s) is not None and lra.get(s) == lrb.get(s) for s in (1, 2, 3, 4))
    checks["lr_schedule"] = {"pass": eq and lra[1] < lra[3], "a": lra, "b": lrb}

    gn = [r.get("actor/grad_norm") for r in la + lb]
    checks["gradients"] = {"pass": all(g is not None and g > 0 for g in gn), "grad_norm": gn}

    text = "".join(open(p).read() for p in sorted(glob.glob(os.path.join(a_dir, "train-*.log"))))
    saves = [d for d in tagged_lines(text, "ckpt-save") if d["path"].rstrip("/").endswith("global_step_2/actor")]
    loads = [d for d in tagged_lines(text, "ckpt-load") if d["path"].rstrip("/").endswith("global_step_2/actor")]
    sv, ld = {d["rank"]: d for d in saves}, {d["rank"]: d for d in loads}
    diffs = {r: {k: (sv[r].get(k), ld.get(r, {}).get(k)) for k in RESTORE_KEYS if sv[r].get(k) != ld.get(r, {}).get(k)}
             for r in sv}
    ok = (len(sv) == 4 and set(ld) == set(sv) and not any(diffs.values())
          and all((sv[r]["optim_states"] or 0) > 0 and (sv[r]["optim_step_max"] or 0) > 0 for r in sv))
    checks["ckpt_restore"] = {"pass": ok, "ranks_saved": sorted(sv), "ranks_loaded": sorted(ld),
                              "mismatch": {r: d for r, d in diffs.items() if d}, "saved": sv}

    def n_full(lr, steps):  # updates with lr > 0 followed by a rollout in the same process
        return sum(1 for s in steps[:-1] if (lr.get(s) or 0) > 0)

    sa_sync = check_sync(os.path.join(a_dir, "sync"), [n_full(lra, [1, 2]), n_full(lra, [3, 4])])
    sb_sync = check_sync(os.path.join(b_dir, "sync"), [n_full(lrb, [1, 2, 3, 4])])
    checks["full_params"] = {"pass": sa_sync["full_params"] and sb_sync["full_params"],
                             "detail": sa_sync["detail"] + sb_sync["detail"], "ranks": [sa_sync["ranks"], sb_sync["ranks"]]}
    checks["vllm_sync"] = {"pass": sa_sync["vllm_sync"] and sb_sync["vllm_sync"]}

    runs = [(m.group(1), int(m.group(2))) for m in re.finditer(r"^=== (\w+) rc=(\d+)", slurm_text, re.M)]
    checks["run_exit_codes"] = {"pass": runs == EXPECTED_RUNS, "runs": runs, "expected": EXPECTED_RUNS}

    mc = os.path.join(os.path.dirname(a_dir.rstrip("/")), "merge_check.json")
    smoke = os.path.join(b_dir, "smoke_eval", "report.json")
    mrep = json.load(open(mc)) if os.path.exists(mc) else {}
    srep = json.load(open(smoke)) if os.path.exists(smoke) else {}
    checks["merge"] = {"pass": bool(mrep.get("pass")) and srep.get("n_total") == 21,
                       "merge_check": {k: mrep.get(k) for k in ("total", "changed", "changed_share", "max_rel")},
                       "smoke_n": srep.get("n_total"), "smoke_macro_em": srep.get("macro_em")}

    i = slurm_text.find("=== guard: changed argument")
    after = slurm_text[i:] if i >= 0 else ""
    m = re.search(r"=== a rc=(\d+)", after)
    checks["guard_refusal"] = {"pass": bool(m) and m.group(1) == "1" and "REFUSED" in after[:m.end()] and
                               "Training Progress" not in after[:m.end()]}
    return {"pass": all(c["pass"] for c in checks.values()), "checks": checks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--slurm_log", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = analyze(args.a, args.b, open(args.slurm_log).read())
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({"pass": rep["pass"], **{k: v["pass"] for k, v in rep["checks"].items()}}, indent=1))
    raise SystemExit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
