"""All Stage-1 report tables, generated from the committed reports in results/ (no recomputation).

  python -m chv.scripts.stage1_tables --results results --out results/STAGE1_TABLES.md

Every number in chv/STAGE1_RESULTS.md, chv/AUDIT_RESULTS.md and chv/STAGE1_REPLICATION_RESULTS.md comes from one of
the files read here; chv/reproduce_stage1_analysis.sh recomputes those files from the banks and Delta scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

SEEDS = ["chv_s17", "chv_s29", "chv_s43"]
LIK = ["likelihood_s17", "likelihood_s29", "likelihood_s43"]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def s(x, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:+.{d}f}"


def ci(c, d: int = 3) -> str:
    return f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def table(head: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def calibration(R: Path) -> str:
    rc = load(R / "banks/r_choice.json")
    rows = [[k, f"{v['agreement']:.3f}", f"{v['coverage']:.3f}"] for k, v in rc["table"].items()]
    txt = f"## Calibration: R pilot ({rc['n_states']} states, EM)\n\n" + table(["R", "Split-half agreement", "Coverage"], rows)
    txt += f"\nChosen R = {rc['R']}, reliable: {rc['reliable']}.\n\n"
    rows = []
    for name, p in [("dev", R / "stage1_rep/dev/reliability.json"), ("audit", R / "audit_final/primary/reliability.json")]:
        r = load(p)
        for ret in ("em", "f1"):
            sh = r[ret]["split_half_R8"]
            rows.append([name, ret.upper(), f"{r[ret]['eligible_fraction']:.2f}", f"{sh['agreement']:.3f}", f"{sh['coverage']:.2f}"])
    txt += "### Split-half reliability of the banks (R = 8 halves)\n\n"
    txt += table(["Bank", "Returns", "Unequal-return states", "Agreement", "Coverage"], rows) + "\n"
    return txt


def primary_pair(orig: Path, rep: Path, title: str, outcome: bool) -> str:
    o, r = load(orig / "report_primary_f1.json"), load(rep / "report_primary_f1.json")
    txt = f"## {title}\n\n{o['n_states']} states, F1 returns.\n\n"
    rows = [[w, f"{o['ha'][w]['ha']:.3f}", f"{r['ha'][w]['ha']:.3f}"] for w in ["sft"] + SEEDS + LIK]
    txt += table(["Writer", "HA original bank", "HA corrected bank"], rows) + "\n"
    rows = [["Delta_HA (CHV - SFT)", s(o["delta_ha"], 4), s(r["delta_ha"], 4)],
            ["95% CI", ci(o["ci95"], 4), ci(r["ci95"], 4)], ["90% CI", ci(o["ci90"], 4), ci(r["ci90"], 4)],
            ["Per seed s17 / s29 / s43", " / ".join(s(o["per_seed_diff"][k]) for k in SEEDS),
             " / ".join(s(r["per_seed_diff"][k]) for k in SEEDS)],
            ["Decision", o["decision"], r["decision"]]]
    for sd in (17, 29, 43):
        a, b = load(orig / f"report_secondary_vs_likelihood_s{sd}.json"), load(rep / f"report_secondary_vs_likelihood_s{sd}.json")
        rows.append([f"CHV - likelihood s{sd}", f"{s(a['delta_ha'])} {ci(a['ci95'])}", f"{s(b['delta_ha'])} {ci(b['ci95'])}"])
    a, b = load(orig / "report_sensitivity_em.json"), load(rep / "report_sensitivity_em.json")
    rows.append(["EM sensitivity (CHV - SFT)", f"{s(a['delta_ha'], 4)} {ci(a['ci95'], 4)} {a['decision']}",
                 f"{s(b['delta_ha'], 4)} {ci(b['ci95'], 4)} {b['decision']}"])
    txt += table(["Contrast", "Original bank", "Corrected bank"], rows) + "\n"
    if outcome:
        a, b = load(orig / "outcome.json")["f1"], load(rep / "outcome.json")["f1"]
        rows = []
        for w in ["sft"] + SEEDS + LIK + ["_sibling_mean"]:
            cell = lambda x: (f"{x['selected_return'][w]:.3f}" + ("" if w in ("sft", "_sibling_mean") else
                              f" ({s(x['paired_vs_baseline'][w]['diff'])} {ci(x['paired_vs_baseline'][w]['ci95'])})"))
            rows.append([w.strip("_"), cell(a), cell(b)])
        txt += "### Outcome check: return of the top-Delta sibling (F1; minus SFT [95% CI])\n\n"
        txt += table(["Writer", "Original bank", "Corrected bank"], rows) + "\n"
    return txt


def training(R: Path) -> str:
    rows = []
    for run in sorted(p.name for p in (R / "writer_runs").iterdir()):
        L = {}
        for line in (R / "writer_runs" / run / "log.jsonl").read_text().splitlines():
            rec = json.loads(line)
            L[rec["update"]] = rec  # a resumed run may log an update twice; keep the last
        recs = [L[k] for k in sorted(L)]
        m = lambda k, sl: float(np.mean([x[k] for x in sl]))
        hrs = sum(x["seconds"] for x in recs) / 3600
        rows.append([run.replace("writer_", ""), str(len(recs)),
                     f"{m('downstream_mean', recs[:10]):+.4f} -> {m('downstream_mean', recs[-10:]):+.4f}",
                     f"{100 * m('copied_mean', recs[:10]):.1f}% -> {100 * m('copied_mean', recs[-10:]):.1f}%",
                     f"{100 * m('zero_adv_group_mean', recs):.0f}%",
                     f"{m('skill_tokens_mean', recs[:10]):.0f} -> {m('skill_tokens_mean', recs[-10:]):.0f}", f"{hrs:.1f}"])
    return ("## Writer training (means of the first and last 10 updates)\n\n'Training signal' is the reward term of each "
            "mode (`downstream_mean`). `_fixbank` = corrected NQ + HotpotQA bank.\n\n"
            + table(["Run", "Updates", "Training signal", "Copied", "Zero-adv groups", "Skill tokens", "Update time (h)"], rows) + "\n")


def dev(R: Path) -> str:
    c = load(R / "dev/controls_span/report_f1.json")
    rows = [[w, f"{v['ha']:.3f}"] for w, v in c["ha"].items()]
    txt = ("## Dev diagnostics (128 states, span scope, F1)\n\n" + table(["Writer / control", "HA"], rows)
           + f"\nctrl_best - ctrl_shuffled {s(c['delta_ha'])} {ci(c['ci95'])}.\n\n")
    return txt


def masked(R: Path) -> str:
    M = R / "stage1_completion/masked"
    rows = []
    for w in ["sft"] + SEEDS + LIK + ["same_question_s17", "trajectory_s17"]:
        r = load(M / f"report_{w}_masked_vs_unmasked.json")
        rows.append([w, f"{r['ha'][w]['ha']:.3f}", f"{r['ha'][w + '_masked']['ha']:.3f}", f"{s(r['delta_ha'])} {ci(r['ci95'])}"])
    txt = "## D1: answer-masked source episodes (dev)\n\n" + table(["Writer", "HA unmasked", "HA masked", "masked - unmasked [95% CI]"], rows)
    a, b = load(M / "report_unmasked_chv_vs_sft.json"), load(M / "report_masked_chv_vs_sft.json")
    txt += (f"\nCHV - SFT unmasked {s(a['delta_ha'], 4)} {ci(a['ci95'])}; masked {s(b['delta_ha'], 4)} {ci(b['ci95'])} "
            f"(per seed {' / '.join(s(b['per_seed_diff'][k + '_masked']) for k in SEEDS)}).\n\n")
    st = load(M / "skill_stats.json")
    rows = [[w, f"{v['parsed']:.2f}", f"{v['truncated']:.2f}", f"{v['words_mean']:.1f}", f"{100 * v['copied_any']:.1f}%",
             f"{100 * v['source_gold_mentioned']:.1f}%"] for w, v in st.items()]
    txt += "### Skill statistics\n\n" + table(["Skills", "Parsed", "Truncated", "Words", "Copied any", "Source gold mentioned"], rows) + "\n"
    return txt


def power(R: Path) -> str:
    rows = []
    for name, p in [("pilot, EM", "power_pilot_em.json"), ("dev, F1", "power_dev_f1.json")]:
        r = load(R / "stage1_completion/power" / p)
        a, n = r["alternative"], r["null"]
        rows.append([name, f"{r['n_bank_states']} x {r['continuations']}", f"{100 * r['states_with_unequal_truth']:.0f}%",
                     f"{r['beta_alt']:.3f}", f"{100 * a['decisions'].get('supported', 0):.1f}%",
                     f"{100 * n['decisions'].get('supported', 0):.1f}% / {100 * n['decisions'].get('evidence_of_harm', 0):.1f}%",
                     f"{a['ci95_width']['p50']:.3f}"])
    return ("## D2: power of the preregistered rule (300 states, R = 16, true gain 0.08)\n\n"
            + table(["Bank", "States x continuations", "Unequal truth", "beta_alt", "P(supported)", "Null: supported / harm",
                     "Median 95% CI width"], rows) + "\n")


def return_gaps(R: Path) -> str:
    rows = []
    for b in ("audit", "dev"):
        for ret in ("f1", "em"):
            g = load(R / f"return_gaps/return_gaps_{b}_{ret}.json")
            st, pg = g["state_gap"], g["unequal_pair_gap"]
            q = lambda d: " / ".join(f"{d['quantiles'][k]:.3f}" for k in ("p10", "p25", "p50", "p75", "p90"))
            rows.append([b, ret.upper(), str(g["n_states"]), f"{g['eligible_fraction']:.3f}", q(st), str(pg["n"]), q(pg),
                         f"{pg['mean']:.3f}"])
    return ("## Return-gap distribution of the HA labels (preregistration Sec. 1)\n\nG = mean continuation return of each "
            "sibling. State gap = max G - min G over all states (0 for all-tied states); pair gap = |G_a - G_b| over the "
            "unequal-return pairs that HA scores. Quantiles p10 / p25 / p50 / p75 / p90.\n\n"
            + table(["Bank", "Returns", "States", "Eligible", "State gap", "Unequal pairs", "Pair gap", "Pair gap mean"], rows)
            + "\n")


def compute(R: Path) -> str:
    import csv
    rows = list(csv.DictReader((R / "compute/stage1_jobs.tsv").open(), delimiter="\t"))
    agg: Dict[str, List[float]] = {}
    for x in rows:
        h = int(x["elapsed_s"]) * int(x["gpus"]) / 3600
        a = agg.setdefault(x["phase"], [0, 0.0, 0, 0.0])
        a[0] += 1
        a[1] += h
        if x["state"] != "COMPLETED":
            a[2] += 1
            a[3] += h
    out = [[k, str(int(v[0])), f"{v[1]:.1f}", f"{int(v[2])} ({v[3]:.1f} GPU-h)"] for k, v in sorted(agg.items())]
    tot = sum(v[1] for v in agg.values())
    rep = sum(v[1] for k, v in agg.items() if "replication" in k)
    out.append(["total", str(len(rows)), f"{tot:.1f}", ""])
    return ("## Measured compute (Slurm accounting, results/compute/stage1_jobs.tsv)\n\nGPU-hours = elapsed x allocated "
            "GPUs (H100 or H200), including failed and cancelled attempts. Proposal estimate for Stage 1: 150 H100-hours.\n\n"
            + table(["Phase", "Jobs", "GPU-hours", "Not completed"], out)
            + f"\nWithout the post-audit replication: {tot - rep:.1f} GPU-hours.\n\n")


def audit_diag(R: Path) -> str:
    D = R / "audit_final/diag"
    rows = []
    for p in sorted(D.glob("report_span_*.json")):
        r = load(p)
        name = p.stem.replace("report_span_", "").replace("_vs_", " - ")
        alt = load(D / p.name.replace("_span_", "_all_"))
        rows.append([name, f"{s(r['delta_ha'])} {ci(r['ci95'])}", f"{s(alt['delta_ha'])} {ci(alt['ci95'])}"])
    for scope in ("span", "all"):
        r = load(D / f"noleak_{scope}_state_exp_vs_state_noexp.json")
        rows.append([f"state_exp - state_noexp, no gold-mention states ({scope})", f"{s(r['delta_ha'])} {ci(r['ci95'])}", ""])
    txt = "## Audit diagnostics (exploratory; Delta_HA [95% CI])\n\n" + table(["Contrast", "Span scope", "All tokens"], rows)
    o = load(D / "outcome_vs_none.json")["f1"]
    rows = [[w, f"{o['selected_return'][w]:.3f}", f"{s(v['diff'])} {ci(v['ci95'])}"] for w, v in o["paired_vs_baseline"].items()]
    txt += "\n### Outcome check vs no skill (F1)\n\n" + table(["Writer", "Selected return", "Minus none [95% CI]"], rows)
    k = load(R / "audit_final/knn/report_audit.json")
    rows = [[m, f"{v:.3f}"] for m, v in k["ha"].items()]
    txt += f"\n### kNN selection ({k['n_states']} states)\n\n" + table(["Policy", "HA"], rows)
    rows = [[m, f"{s(v['diff'])} {ci(v['ci95'])}", f"{v['improved']:.2f} / {v['tied']:.2f} / {v['worse']:.2f}"]
            for m, v in k["ha_paired"].items()]
    txt += "\n" + table(["Paired contrast", "Diff [95% CI]", "Improved / tied / worse"], rows) + "\n"
    return txt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    R = Path(args.results)
    parts = ["# Stage 1 tables (generated by chv/scripts/stage1_tables.py from results/; do not edit)\n\n",
             calibration(R), return_gaps(R),
             primary_pair(R / "audit_final/primary", R / "stage1_rep/audit",
                          "Audit primary analysis (original = preregistered, confirmatory; corrected bank = exploratory "
                          "replication)", outcome=True),
             dev_primary(R),
             dev(R), training(R), masked(R), power(R), audit_diag(R), compute(R)]
    text = "".join(parts)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


def dev_primary(R: Path) -> str:
    o, r = load(R / "dev/report_f1.json"), load(R / "stage1_rep/dev/report_primary_f1.json")
    rows = [[w, f"{o['ha'][w]['ha']:.3f}", f"{r['ha'][w]['ha']:.3f}"] for w in ["sft"] + SEEDS + LIK]
    txt = f"## Dev primary analysis ({o['n_states']} states, F1)\n\n" + table(["Writer", "HA original bank", "HA corrected bank"], rows)
    rows = [["Delta_HA (CHV - SFT) [95% CI]", f"{s(o['delta_ha'], 4)} {ci(o['ci95'])}", f"{s(r['delta_ha'], 4)} {ci(r['ci95'])}"],
            ["Per seed", " / ".join(s(o["per_seed_diff"][k]) for k in SEEDS), " / ".join(s(r["per_seed_diff"][k]) for k in SEEDS)],
            ["Stage-2 gate (>= 0.05)", "met" if o["delta_ha"] >= 0.05 else "not met", "met" if r["delta_ha"] >= 0.05 else "not met"]]
    return txt + "\n" + table(["Contrast", "Original bank", "Corrected bank"], rows) + "\n"


if __name__ == "__main__":
    main()
