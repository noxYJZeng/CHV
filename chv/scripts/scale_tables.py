"""Model-scale comparison table (chv/scale/PLAN.md Sec. 6), generated from the committed reports.

Columns: the 1.7B preregistered audit (HotpotQA-only training bank), the 1.7B corrected-bank replication (the same
procedure as the scale runs), and each results/scale_<scale>/ that has an audit report. A scale without an audit
report gets a dev-only column. Descriptive: there is no test across scales.

  python -m chv.scripts.scale_tables --results results --out results/SCALE_TABLES.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from chv.scripts.stage1_tables import LIK, SEEDS, ci, load, s, table

SCALES = ["4b", "8b"]
# Columns that are reported but are not a test of CHV (chv/scale/PLAN.md A3).
INVALID = {"Qwen3-8B": "pi_0 emits no parsable action for most siblings (PLAN A3)"}
# Valid columns whose HA measurement is weak (positive control does not separate; PLAN A3).
CAVEAT = {"Qwen3-4B": "weak: the label-leaking control does not separate (PLAN A3)"}


def opt(p: Path) -> Optional[dict]:
    return load(p) if p.is_file() else None


def last10(runs: Path, run: str) -> Optional[float]:
    p = runs / run / "log.jsonl"
    if not p.is_file():
        return None
    L = {}
    for line in p.read_text().splitlines():
        rec = json.loads(line)
        L[rec["update"]] = rec
    recs = [L[k] for k in sorted(L)][-10:]
    return float(np.mean([x["downstream_mean"] for x in recs]))


def gpu_hours(tsv: Path, stage1: bool) -> Optional[float]:
    if not tsv.is_file():
        return None
    rows = [l.split("\t") for l in tsv.read_text().splitlines()[1:] if l.strip()]
    if stage1:  # job_id name phase state elapsed_s gpus gpu_type start
        return sum(int(r[4]) * int(r[5]) for r in rows) / 3600
    from chv.scripts.scale_profile import gpus  # job_id name state elapsed_s alloc_tres start
    return sum(int(r[3] or 0) * gpus(r[4]) for r in rows) / 3600


def column(name: str, audit: Path, dev: Optional[dict], banks: Path, runs: Path, run_tag: str, controls: Optional[Path],
           masked: Optional[dict], gh: Optional[float]) -> Dict[str, str]:
    c: Dict[str, str] = {"": name}
    p = opt(audit / "report_primary_f1.json")
    if p:
        c["Audit HA: SFT"] = f"{p['ha']['sft']['ha']:.3f}"
        c["Audit HA: CHV s17 / s29 / s43"] = " / ".join(f"{p['ha'][k]['ha']:.3f}" for k in SEEDS)
        c["Audit HA: likelihood s17 / s29 / s43"] = " / ".join(f"{p['ha'][k]['ha']:.3f}" for k in LIK)
        c["Delta_HA (CHV - SFT) [95% CI]"] = f"{s(p['delta_ha'], 4)} {ci(p['ci95'], 4)}"
        c["Per seed s17 / s29 / s43"] = " / ".join(s(p["per_seed_diff"][k]) for k in SEEDS)
        c["Decision (preregistered rule)"] = p["decision"]
        rel = load(audit / "reliability.json")
        sh = rel["f1"]["split_half_R8"]
        c["Audit eligible states; split-half agreement / coverage"] = (
            f"{rel['f1']['eligible_fraction']:.2f}; {sh['agreement']:.3f} / {sh['coverage']:.2f}")
        em = load(audit / "report_sensitivity_em.json")
        c["EM sensitivity [95% CI]"] = f"{s(em['delta_ha'], 4)} {ci(em['ci95'], 4)}"
        c["CHV - likelihood s17 / s29 / s43"] = " / ".join(
            s(load(audit / f"report_secondary_vs_likelihood_s{sd}.json")["delta_ha"]) for sd in (17, 29, 43))
        o = load(audit / "outcome.json")["f1"]["paired_vs_baseline"]
        c["Outcome check CHV - SFT s17 / s29 / s43"] = " / ".join(s(o[k]["diff"]) for k in SEEDS)
    if controls is not None:
        cb = opt(controls / "report_span_ctrl_best_vs_ctrl_shuffled.json")
        if cb:
            c["Audit ctrl_best - ctrl_shuffled [95% CI]"] = f"{s(cb['delta_ha'])} {ci(cb['ci95'])}"
    if dev:
        c["Dev Delta_HA (CHV - SFT) [95% CI]"] = f"{s(dev['delta_ha'], 4)} {ci(dev['ci95'], 4)}"
    if masked:
        c["Dev answer-masked Delta_HA [95% CI]"] = f"{s(masked['delta_ha'], 4)} {ci(masked['ci95'], 4)}"
    rc = opt(banks / "r_choice.json")
    if rc:
        c["R (pilot rule); reliable"] = f"{rc['R']}; {rc['reliable']}"
    tr = [last10(runs, f"writer_{k}{run_tag}") for k in SEEDS]
    if all(t is not None for t in tr):
        c["CHV training signal, last 10 updates"] = " / ".join(f"{t:+.4f}" for t in tr)
    if gh is not None:
        c["GPU-hours (all jobs)"] = f"{gh:.1f}"
    return c


def build(R: Path) -> str:
    cols = [column("1.7B preregistered audit", R / "audit_final/primary", opt(R / "dev/report_f1.json"), R / "banks",
                   R / "writer_runs", "", R / "audit_final/diag", opt(R / "stage1_completion/masked/report_masked_chv_vs_sft.json"),
                   gpu_hours(R / "compute/stage1_jobs.tsv", True)),
            column("1.7B corrected bank", R / "stage1_rep/audit", opt(R / "stage1_rep/dev/report_primary_f1.json"),
                   R / "banks", R / "writer_runs", "_fixbank", None, None, None)]
    for sc in SCALES:
        S = R / f"scale_{sc}"
        if not S.is_dir():
            continue
        cols.append(column(f"Qwen3-{sc.upper()}", S / "audit/primary", opt(S / "dev/report_f1.json"), S / "banks",
                           S / "writer_runs", "", S / "audit/controls",
                           opt(S / "stage1_completion/masked/report_masked_chv_vs_sft.json"),
                           gpu_hours(S / "compute/jobs.tsv", False)))
    from chv.scripts.sibling_validity import BANKS, validity
    names = {"1.7B preregistered audit": "1.7B", "1.7B corrected bank": "1.7B", "Qwen3-4B": "4B", "Qwen3-8B": "8B"}
    for c in cols:
        p = R / BANKS[names[c[""]]]
        if p.exists():
            v = validity(p)
            c["Audit siblings: search / answer / empty (pi_0 validity, A3)"] = (
                f"{v['search']:.1%} / {v['answer']:.1%} / {v['empty']:.1%}")
        if c[""] in INVALID:
            c["Valid test of CHV"] = f"no: {INVALID[c['']]}"
            if "Decision (preregistered rule)" in c:
                c["Decision (preregistered rule)"] += " (invalid, A3)"
        else:
            c["Valid test of CHV"] = f"yes, {CAVEAT[c['']]}" if c[""] in CAVEAT else "yes"
    keys: List[str] = []
    for c in cols:
        keys += [k for k in c if k and k not in keys]
    rows = [[k] + [c.get(k, "n/a") for c in cols] for k in keys]
    head = ("# Model-scale comparison (generated by chv/scripts/scale_tables.py; do not edit)\n\n"
            "Each column is one model as actor, scorer and writer base (chv/scale/PLAN.md). F1 returns. The decision "
            "applies the preregistered rule to that model's own audit bank; there is no test across scales. "
            "The 1.7B GPU-hours include the post-audit replication.\n\n")
    return head + table([""] + [c[""] for c in cols], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/SCALE_TABLES.md")
    args = ap.parse_args()
    txt = build(Path(args.results))
    Path(args.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
