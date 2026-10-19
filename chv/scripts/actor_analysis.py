"""Group-1 analysis of chv/ACTOR_PLAN.md: seed-mean paired comparisons of the final Actors.

For each comparison A - B, the per-question difference is averaged over the seeds (same questions in every
run), then resampled within each test set (B = 10,000) and macro-averaged over the 7 sets. The per-seed
differences are reported next to it. Decision wording as fixed in the plan:
  difference   95% CI excludes 0 and all seeds share the sign
  equivalence  90% CI inside +-1 EM point and every per-seed difference inside +-2
  inconclusive otherwise
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COMPARISONS = [("frozen_chv", "frozen_sft"), ("frozen_sft", "grpo"), ("seed_sync", "grpo"),
               ("frozen_chv", "seed_sync")]
SEEDS = (17, 29, 43)


def load(ev: Path, cond: str, seed: int) -> dict:
    return json.loads((ev / f"{cond}_s{seed}.json").read_text())


def per_question(run: dict, metric: str) -> dict:
    return run["per_question" if metric == "em" else "per_question_f1"]


def compare(runs: dict, a: str, b: str, metric: str, seeds=SEEDS, n_boot: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    sets = sorted(per_question(runs[(a, seeds[0])], metric))
    diffs = []  # per set: (n_seeds, n_q) array of A - B, in points
    for s in sets:
        qids = sorted(per_question(runs[(a, seeds[0])], metric)[s])
        diffs.append(np.array([[100 * (per_question(runs[(a, sd)], metric)[s][q]
                                       - per_question(runs[(b, sd)], metric)[s][q]) for q in qids]
                               for sd in seeds]))
    per_seed = [float(np.mean([d[i].mean() for d in diffs])) for i in range(len(seeds))]
    mean_q = [d.mean(axis=0) for d in diffs]
    point = float(np.mean([m.mean() for m in mean_q]))
    boot = np.zeros(n_boot)
    for m in mean_q:
        idx = rng.integers(0, len(m), size=(n_boot, len(m)))
        boot += m[idx].mean(axis=1)
    boot /= len(mean_q)
    ci90 = [float(x) for x in np.percentile(boot, [5, 95])]
    ci95 = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
    same_sign = all(x > 0 for x in per_seed) or all(x < 0 for x in per_seed)
    if (ci95[0] > 0 or ci95[1] < 0) and same_sign:
        verdict = "difference"
    elif -1 < ci90[0] and ci90[1] < 1 and all(abs(x) < 2 for x in per_seed):
        verdict = "practical_equivalence"
    else:
        verdict = "inconclusive"
    return {"a": a, "b": b, "metric": metric, "diff": point, "ci90": ci90, "ci95": ci95,
            "per_seed": dict(zip(map(str, seeds), per_seed)), "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ev = Path(args.eval_dir)
    conds = sorted({c for pair in COMPARISONS for c in pair})
    runs = {(c, s): load(ev, c, s) for c in conds for s in SEEDS}
    out = {"runs": {f"{c}_s{s}": {k: r[k] for k in ("macro_em", "macro_f1", "em", "f1", "mean_turns")}
                    for (c, s), r in runs.items()},
           "seed_mean": {c: {m: float(np.mean([runs[(c, s)][f"macro_{m}"] for s in SEEDS])) for m in ("em", "f1")}
                         for c in conds},
           "comparisons": [compare(runs, a, b, m) for a, b in COMPARISONS for m in ("em", "f1")]}
    Path(args.out).write_text(json.dumps(out, indent=1))
    for c in out["comparisons"]:
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items()}))


if __name__ == "__main__":
    main()
