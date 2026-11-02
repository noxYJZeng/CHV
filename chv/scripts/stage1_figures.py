"""All Stage-1 report figures, drawn from the committed reports in results/ (no recomputation).

  python -m chv.scripts.stage1_figures --results results --out results/figures

Writes PDF (for the report) and PNG (for the README) versions of:
  fig_training      writer training curves: training signal, copy rate, zero-advantage groups (100 / 50 updates)
  fig_delta_ha      Delta_HA (CHV - SFT) with 95% / 90% intervals and per-seed differences, audit and dev
  fig_ha_writers    HA per writer on the audit (original and corrected bank) and the dev scorer controls
  fig_return_gaps   return-gap distribution of the audit and dev banks (results/return_gaps/)
  fig_power         D2 power simulation: decision frequencies and 95% interval width vs the observed audit width
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEEDS = ["chv_s17", "chv_s29", "chv_s43"]
LIK = ["likelihood_s17", "likelihood_s29", "likelihood_s43"]
C_CHV, C_LIK, C_SFT, C_DIAG = "#1f5fa8", "#d9822b", "#555555", "#3a9a5b"
TARGET, EQUIV = 0.08, 0.03
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 150})


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def save(fig, out: Path, name: str, rect=(0, 0, 1, 1)) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.png", dpi=200, metadata={"Software": None})
    plt.close(fig)


def run_log(R: Path, run: str) -> dict:
    L = {}
    for line in (R / "writer_runs" / run / "log.jsonl").read_text().splitlines():
        rec = json.loads(line)
        L[rec["update"]] = rec  # a resumed run may log an update twice; keep the last
    u = np.array(sorted(L))
    return {"update": u, **{k: np.array([L[i][k] for i in u]) for k in ("downstream_mean", "copied_mean", "zero_adv_group_mean")}}


def smooth(x: np.ndarray, w: int = 5) -> np.ndarray:
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")


def fig_training(R: Path, out: Path) -> None:
    groups = [("CHV\n(gate-return covariance)", [(f"writer_{s}", f"writer_{s}_fixbank") for s in SEEDS], C_CHV),
              ("Likelihood gain", [(f"writer_{s}", f"writer_{s}_fixbank") for s in LIK], C_LIK),
              ("Single-seed diagnostics\n(50 updates)", [("writer_same_question_s17", None), ("writer_trajectory_s17", None)], C_DIAG)]
    cols = [("downstream_mean", "training signal"), ("copied_mean", "copied (share of skills)"),
            ("zero_adv_group_mean", "zero-advantage groups")]
    fig, ax = plt.subplots(3, 3, figsize=(9.0, 6.0), sharex=True)
    for i, (title, runs, color) in enumerate(groups):
        for j, (key, label) in enumerate(cols):
            a = ax[i, j]
            for n, (orig, fix) in enumerate(runs):
                shade = [1.0, 0.7, 0.45][n]
                for run, ls in ((orig, "-"), (fix, "--")):
                    if run is None:
                        continue
                    L = run_log(R, run)
                    a.plot(L["update"], L[key], color=color, alpha=0.12 * shade, lw=0.6)
                    lab = run.replace("writer_", "").replace("_fixbank", " (corrected bank)")
                    a.plot(L["update"], smooth(L[key]), color=color, alpha=shade, lw=1.0, ls=ls, label=lab)
            if key == "downstream_mean":
                a.axhline(0, color="k", lw=0.5)
            if i == 0:
                a.set_title(label)
            if i == 2:
                a.set_xlabel("update")
        ax[i, 0].set_ylabel(title, fontsize=7.5)
        ax[i, 2].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Writer training (thin: per update; thick: 5-update moving mean; dashed: corrected NQ + HotpotQA bank)",
                 fontsize=8)
    save(fig, out, "fig_training")


def fig_delta_ha(R: Path, out: Path) -> None:
    M = R / "stage1_completion/masked"
    rows = [("Audit, F1 (preregistered, confirmatory)", R / "audit_final/primary/report_primary_f1.json", ""),
            ("Audit, F1, corrected bank (replication)", R / "stage1_rep/audit/report_primary_f1.json", ""),
            ("Audit, EM sensitivity", R / "audit_final/primary/report_sensitivity_em.json", ""),
            ("Audit, EM, corrected bank", R / "stage1_rep/audit/report_sensitivity_em.json", ""),
            ("Dev, F1", R / "dev/report_f1.json", ""),
            ("Dev, F1, corrected bank", R / "stage1_rep/dev/report_primary_f1.json", ""),
            ("Dev, F1, answer-masked sources (D1)", M / "report_masked_chv_vs_sft.json", "_masked")]
    fig, a = plt.subplots(figsize=(7.2, 3.3))
    a.axvspan(-EQUIV, EQUIV, color="0.92", zorder=0, label=f"equivalence margin (+/-{EQUIV})")
    a.axvline(0, color="k", lw=0.6)
    a.axvline(TARGET, color="0.4", ls="--", lw=0.8, label=f"hypothesised gain {TARGET}")
    for y, (label, p, suf) in enumerate(rows):
        r = load(p)
        c = C_CHV if label.startswith("Audit") else C_SFT
        a.plot(r["ci95"], [-y, -y], color=c, lw=1.0)
        a.plot(r["ci90"], [-y, -y], color=c, lw=3.0, solid_capstyle="butt")
        a.plot(r["delta_ha"], -y, "o", color=c, ms=4.5, mec="white", mew=0.6, zorder=3)
        a.plot([r["per_seed_diff"][k + suf] for k in SEEDS], [-y - 0.22] * 3, "|", color=c, ms=5, alpha=0.8)
        a.text(0.125, -y, f"{r['delta_ha']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  {r['decision']}",
               va="center", fontsize=6.5)
    a.set_yticks([-y for y in range(len(rows))], [r[0] for r in rows])
    a.set_xlim(-0.07, 0.125)
    a.set_xlabel("Delta_HA, CHV - SFT (dot: mean of 3 seeds; thick: 90% CI; thin: 95% CI; ticks: per seed)")
    a.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, out, "fig_delta_ha")


def fig_ha_writers(R: Path, out: Path) -> None:
    o = load(R / "audit_final/primary/report_primary_f1.json")["ha"]
    r = load(R / "stage1_rep/audit/report_primary_f1.json")["ha"]
    c = load(R / "dev/controls_span/report_f1.json")["ha"]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ws = ["sft"] + SEEDS + LIK
    x = np.arange(len(ws))
    colors = [C_SFT] + [C_CHV] * 3 + [C_LIK] * 3
    ax[0].bar(x - 0.2, [o[w]["ha"] for w in ws], 0.4, color=colors, label="original bank (confirmatory)")
    ax[0].bar(x + 0.2, [r[w]["ha"] for w in ws], 0.4, color=colors, alpha=0.45, hatch="///", label="corrected bank")
    ax[0].set_xticks(x, [w.replace("likelihood", "lik") for w in ws], rotation=30, ha="right")
    ax[0].set_title("Audit HA per writer (300 states, F1)", loc="left")
    ax[0].legend(fontsize=6.5, loc="upper right")
    order = ["ctrl_best", "ctrl_answer", "ctrl_shuffled", "ctrl_worst", "sft"] + SEEDS + LIK + ["same_question_s17", "trajectory_s17"]
    order = [w for w in order if w in c]
    col = {"ctrl_best": C_DIAG, "ctrl_answer": C_DIAG, "ctrl_shuffled": "0.6", "ctrl_worst": "#b03a2e", "sft": C_SFT}
    ax[1].bar(range(len(order)), [c[w]["ha"] for w in order],
              color=[col.get(w, C_CHV if w.startswith("chv") else C_LIK if w.startswith("lik") else C_DIAG) for w in order])
    ax[1].set_xticks(range(len(order)), [w.replace("likelihood", "lik").replace("same_question", "sameq")
                                         .replace("trajectory", "traj") for w in order], rotation=50, ha="right")
    ax[1].set_title("Dev controls and writers (128 states, F1)", loc="left")
    for a in ax:
        a.axhline(0.5, color="k", lw=0.6, ls=":")
        a.set_ylim(0.3, 0.72)
        a.set_ylabel("HA")
    save(fig, out, "fig_ha_writers")


def fig_return_gaps(R: Path, out: Path) -> None:
    G = R / "return_gaps"
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for name, c in (("audit", C_CHV), ("dev", C_SFT)):
        g = load(G / f"return_gaps_{name}_f1.json")
        edges = np.asarray(g["bin_edges"])
        for a, key, title in ((ax[0], "state_gap", "per state: max G - min G (all states)"),
                              (ax[1], "unequal_pair_gap", "per unequal-return pair: |G_a - G_b|")):
            h = np.asarray(g[key]["hist_counts"], float)
            a.stairs(h / h.sum(), edges, color=c, lw=1.2,
                     label=f"{name} ({g['n_states']} states, eligible {g['eligible_fraction']:.2f}; "
                           f"median {g[key]['quantiles']['p50']:.3f})")
            a.set_title(title, loc="left")
            a.set_xlabel("return gap (F1)")
            a.set_ylabel("share")
    for a in ax:
        a.legend(fontsize=6)
    save(fig, out, "fig_return_gaps")


def fig_power(R: Path, out: Path) -> None:
    P = R / "stage1_completion/power"
    obs = load(R / "audit_final/primary/report_primary_f1.json")["ci95"]
    obs_w = obs[1] - obs[0]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.6))
    dec = [("supported", C_DIAG), ("inconclusive", "0.75"), ("evidence_of_harm", "#b03a2e")]
    labels, k = [], 0
    for name, f in (("pilot, EM", "power_pilot_em.json"), ("dev, F1", "power_dev_f1.json")):
        r = load(P / f)
        for scen in ("alternative", "null"):
            left = 0.0
            for d, c in dec:
                v = r[scen]["decisions"].get(d, 0.0)
                ax[0].barh(k, v, left=left, color=c, label=d if k == 0 else None)
                if v >= 0.06:
                    ax[0].text(left + v / 2, k, f"{v:.2f}", ha="center", va="center", fontsize=6.5)
                left += v
            q = r[scen]["ci95_width"]
            ax[1].plot([q["p10"], q["p90"]], [k, k], color=C_CHV, lw=2)
            ax[1].plot(q["p50"], k, "o", color=C_CHV, ms=4)
            labels.append(f"{name}, {'gain 0.08' if scen == 'alternative' else 'gain 0'}")
            k += 1
    for a in ax:
        a.set_yticks(range(k), labels)
        a.invert_yaxis()
    ax[0].set_xlabel("share of 500 simulated audits")
    ax[0].set_title("Decision of the preregistered rule (300 states, R = 16)", loc="left")
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=6.5, loc="lower center", ncol=3)
    ax[1].axvline(obs_w, color="k", ls="--", lw=0.8, label=f"observed audit 95% CI width {obs_w:.3f}")
    ax[1].set_xlabel("95% CI width (bar p10-p90, dot median)")
    ax[1].set_title("Interval width", loc="left")
    ax[1].legend(fontsize=6)
    save(fig, out, "fig_power", rect=(0, 0.08, 1, 1))


FIGURES = [fig_training, fig_delta_ha, fig_ha_writers, fig_return_gaps, fig_power]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in FIGURES:
        f(Path(args.results), out)
        print(f"wrote {out / f.__name__}.pdf/.png")


if __name__ == "__main__":
    main()
