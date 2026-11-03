"""Throughput check of a model-scale extension before the main phase (chv/scale/PLAN.md Sec. 3).

Measured: the jobs of `PHASE=warmstart` (Slurm accounting) and the 5-update CHV profile run. Projected: every job of
`PHASE=main` and `PHASE=audit`, from the measured throughput and the per-job ratios of the 1.7B Stage 1
(results/writer_runs/*/log.jsonl, results/compute/stage1_jobs.tsv). Prints the budget check of PLAN.md Sec. 3.

  python -m chv.scripts.scale_profile --scale 4b --data $DATA --out results/scale_4b/profile/profile.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
BUDGET = {"4b": 100.0, "8b": 200.0}         # GPU-hours for the whole scale, PLAN.md Sec. 3
WRITER_LIMIT_H = {"4b": 8.0, "8b": 12.0}    # time limit of one writer link (chv/ice/scale.sh)
BANK_LIMIT_H = {"4b": 12.0, "8b": 16.0}
# 1.7B Stage 1, one GPU each (results/compute/stage1_jobs.tsv): dev evaluation, span controls, audit (primary and
# controls, from the replication evaluation of dev + audit); the answer-masked job has no accounting row (planned at
# 1 GPU-h, STAGE1_COMPLETION.md), so its planned value is used.
EVAL_REF_S = {"eval-dev": 892, "controls": 728, "masked": 3600, "audit": 1211}
STATES = {"train": 640 * 4, "dev": 128 * 8, "audit": 300 * 8 * 2}  # states x K (x 2 for the outcome continuations)


def median_seconds(log: Path) -> float:
    return statistics.median(json.loads(l)["seconds"] for l in log.read_text().splitlines() if l.strip())


def ref_ratios(root: Path) -> Dict[str, float]:
    """Seconds per update of each writer mode relative to CHV, 1.7B corrected-bank and diagnostic runs."""
    w = root / "results/writer_runs"
    chv = median_seconds(w / "writer_chv_s17_fixbank/log.jsonl")
    return {"chv": 1.0, "chv_s": chv,
            "likelihood": median_seconds(w / "writer_likelihood_s17_fixbank/log.jsonl") / chv,
            "same_question": median_seconds(w / "writer_same_question_s17/log.jsonl") / chv,
            "trajectory": median_seconds(w / "writer_trajectory_s17/log.jsonl") / chv}


def gpus(tres: str) -> int:
    m = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", tres)
    return int(m.group(1)) if m else 0


def accounting(data: Path, sacct_tsv: str = None) -> Dict[str, dict]:
    """Last submission of each warmstart step: {step: {id, state, elapsed_s, gpus}}."""
    ids = {}
    for line in (data / "logs/scale_jobs.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and not line.startswith("=="):
            ids[parts[0]] = parts[1]
    if sacct_tsv:
        rows = Path(sacct_tsv).read_text().splitlines()
    else:
        rows = subprocess.run(["sacct", "-X", "-P", "-n", "-j", ",".join(ids.values()),
                               "-o", "JobID,State,ElapsedRaw,AllocTRES"], check=True, text=True,
                              capture_output=True).stdout.splitlines()
    acct = {}
    for r in rows:
        jid, state, el, tres = r.split("|")[:4]
        acct[jid] = {"id": jid, "state": state, "elapsed_s": int(el or 0), "gpus": gpus(tres)}
    return {step: acct[j] for step, j in ids.items() if j in acct}


def project(scale: str, data: Path, sacct_tsv: str = None, root: Path = ROOT) -> dict:
    acct = accounting(data, sacct_tsv)
    need = ["smoke", "wsdata", "sft", "bank-pilot", "bank-train", "profile"]
    missing = [s for s in need if s not in acct or not acct[s]["state"].startswith("COMPLETED")]
    if missing:
        raise SystemExit(f"warmstart steps not completed: {missing}")
    ref = ref_ratios(root)
    log = data / "chv/runs/writer_chv_s17_profile/log.jsonl"
    sec = median_seconds(log)
    startup = max(0.0, acct["profile"]["elapsed_s"] - sum(json.loads(l)["seconds"] for l in log.read_text().splitlines()))
    r = sec / ref["chv_s"]
    rows: List[dict] = [{"item": s, "kind": "measured", "jobs": 1, "gpus": acct[s]["gpus"],
                         "gpu_h": acct[s]["gpus"] * acct[s]["elapsed_s"] / 3600} for s in need]
    bank = acct["bank-train"]["elapsed_s"] / STATES["train"]
    for b in ("dev", "audit"):
        h = bank * STATES[b] / 3600
        rows.append({"item": f"bank-{b}", "kind": "projected", "jobs": 1, "gpus": 1, "gpu_h": h,
                     "fits_limit": h < BANK_LIMIT_H[scale] - 0.5})
    links = {}
    for mode, upd, n in (("chv", 100, 3), ("likelihood", 100, 3), ("same_question", 50, 1), ("trajectory", 50, 1)):
        h = (startup + upd * sec * ref[mode]) / 3600
        links[mode] = math.ceil(h / (WRITER_LIMIT_H[scale] - 0.25))
        rows.append({"item": f"writer-{mode} x{n}", "kind": "projected", "jobs": n * links[mode], "gpus": 1,
                     "gpu_h": n * h, "hours_per_run": h, "links_per_run": links[mode]})
    for item, ref_s in EVAL_REF_S.items():
        rows.append({"item": item, "kind": "projected", "jobs": 1, "gpus": 1, "gpu_h": ref_s * r / 3600})
    total = sum(x["gpu_h"] for x in rows)
    writers = {x["item"]: x["hours_per_run"] for x in rows if "hours_per_run" in x}
    # two writer chains at a time, in the pairs of submit_scale.sh; everything else one after the other
    c, l = writers["writer-chv x3"], writers["writer-likelihood x3"]
    pair_h = c + max(c, l) + l + max(writers["writer-same_question x1"], writers["writer-trajectory x1"])
    banks_h = max(x["gpu_h"] for x in rows if x["item"] in ("bank-dev", "bank-audit"))
    evals_h = sum(x["gpu_h"] for x in rows if x["item"] in EVAL_REF_S)
    ok = total <= BUDGET[scale] and all(x.get("fits_limit", True) for x in rows)
    return {"scale": scale, "seconds_per_update_chv": sec, "ref_seconds_per_update_chv_1p7b": ref["chv_s"],
            "throughput_ratio_vs_1p7b": r, "startup_s": startup, "rows": rows, "total_gpu_h": total,
            "budget_gpu_h": BUDGET[scale], "writer_links": max(links.values()),
            "wall_h_without_queue": pair_h + banks_h + evals_h, "go": ok}


def render(p: dict) -> str:
    out = [f"scale {p['scale']}: {p['seconds_per_update_chv']:.1f} s per CHV update "
           f"({p['throughput_ratio_vs_1p7b']:.2f} x the 1.7B run), startup {p['startup_s'] / 60:.0f} min", "",
           "| Item | Measured / projected | Jobs | GPU-h |", "|---|---|---|---|"]
    out += [f"| {x['item']} | {x['kind']} | {x['jobs']} | {x['gpu_h']:.1f} |" for x in p["rows"]]
    out += ["", f"Total {p['total_gpu_h']:.1f} GPU-h, budget {p['budget_gpu_h']:.0f}; writer links per run: "
            f"WRITER_LINKS={p['writer_links']}; wall time without queueing about {p['wall_h_without_queue']:.0f} h.",
            "GO" if p["go"] else "OVER BUDGET OR JOB LIMIT: apply PLAN.md Sec. 3 before PHASE=main"]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=sorted(BUDGET), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sacct", help="sacct -X -P -n -o JobID,State,ElapsedRaw,AllocTRES output (default: run sacct)")
    ap.add_argument("--out")
    args = ap.parse_args()
    p = project(args.scale, Path(args.data), args.sacct)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(p, indent=1) + "\n")
        Path(args.out).with_suffix(".md").write_text(render(p) + "\n")
    print(render(p))


if __name__ == "__main__":
    main()
