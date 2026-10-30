"""Stage-1 power and interval-width simulation (preregistered "the pilot simulates power and interval width";
implemented after the audit, 2026-10-30, see chv/STAGE1_COMPLETION.md).

Model. For a bank state with continuation matrix M (K siblings x C continuations), the true sibling value is
v = M.mean(1). A simulated writer's likelihood shift is Delta_k = beta * z(v)_k + eps_k, eps ~ N(0, 1) i.i.d. per
writer, state and sibling (z = within-state standardization; 0 when v is constant). The SFT writer has beta = 0
(HA 0.5); each of the three CHV seeds has beta = beta_alt (alternative) or 0 (null) with its own noise. beta_alt is
calibrated so that the expected HA gain over the SFT writer is --target under the HA labels of the simulation.

One simulated audit: --n_states states drawn with replacement within data source (bank proportions); per state
--label_R label continuations per sibling, without replacement when C >= 2 * label_R, otherwise with replacement;
the same paired bootstrap (chv.ha.bootstrap_delta_ha, --B draws) and decision rule (chv.ha.decide, reliability
not met, as on the audit) as the primary analysis.

  python -m chv.scripts.power_sim --bank banks/pilot.jsonl --returns em --out power_pilot_em.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from chv.fork import Fork
from chv.ha import _ha_vectorized, bootstrap_delta_ha, decide, interval
from chv.returns import returns_matrix

CHV_KEYS = ("chv_s17", "chv_s29", "chv_s43")


def zscore(v: np.ndarray) -> np.ndarray:
    sd = v.std(1, keepdims=True)
    return np.where(sd > 0, (v - v.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0), 0.0)


def draw_labels(M: np.ndarray, idx: np.ndarray, label_R: int, rng: np.random.Generator) -> np.ndarray:
    """S x K x label_R label continuations for the states idx of M (N x K x C)."""
    C = M.shape[2]
    if C >= 2 * label_R:
        cols = np.argsort(rng.random((len(idx), C)), axis=1)[:, :label_R]
    else:
        cols = rng.integers(0, C, size=(len(idx), label_R))
    return np.take_along_axis(M[idx], cols[:, None, :], axis=2)


def expected_gain(beta: float, M, Z, label_R, rng, reps: int) -> float:
    gains = []
    for _ in range(reps):
        idx = np.arange(len(M))
        G = draw_labels(M, idx, label_R, rng).mean(2)
        alt = beta * Z + rng.standard_normal(Z.shape)
        base = rng.standard_normal(Z.shape)
        gains.append(_ha_vectorized(alt, G, 1e-6) - _ha_vectorized(base, G, 1e-6))
    return float(np.mean(gains))


def calibrate(target: float, M, Z, label_R, rng, reps: int = 400) -> float:
    lo, hi = 0.0, 4.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if expected_gain(mid, M, Z, label_R, rng, reps) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(beta: float, M, Z, strata, n_states, label_R, B, sims, rng):
    groups = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    share = {s: len(g) / len(strata) for s, g in groups.items()}
    sizes = {s: int(round(n_states * share[s])) for s in groups}
    out = []
    for _ in range(sims):
        idx = np.concatenate([rng.choice(groups[s], size=sizes[s], replace=True) for s in sorted(groups)])
        Rm = draw_labels(M, idx, label_R, rng)
        z = Z[idx]
        deltas = {"sft": rng.standard_normal(z.shape)}
        for k in CHV_KEYS:
            deltas[k] = beta * z + rng.standard_normal(z.shape)
        boot = bootstrap_delta_ha(list(Rm), deltas, list(strata[idx]), list(CHV_KEYS), "sft", B=B,
                                  seed=int(rng.integers(2 ** 31)))
        lo95, hi95 = interval(boot["draws"], 0.95)
        lo90, hi90 = interval(boot["draws"], 0.90)
        out.append({"delta_ha": boot["delta_ha"], "ci95_width": hi95 - lo95, "ci90_width": hi90 - lo90,
                    "decision": decide(boot, reliability_ok=False)})
    dec = Counter(r["decision"] for r in out)
    q = lambda k: dict(zip(["p10", "p50", "p90"], np.quantile([r[k] for r in out], [0.1, 0.5, 0.9]).tolist()))
    return {"beta": beta, "sims": sims, "decisions": {k: v / sims for k, v in sorted(dec.items())},
            "delta_ha": q("delta_ha"), "ci95_width": q("ci95_width"), "ci90_width": q("ci90_width")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--returns", choices=["em", "f1"], required=True)
    ap.add_argument("--n_states", type=int, default=300)
    ap.add_argument("--label_R", type=int, default=16)
    ap.add_argument("--target", type=float, default=0.08)
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    M = np.stack([returns_matrix(f, args.returns) for f in forks])  # N x K x C
    strata = np.asarray([f.data_source for f in forks])
    Z = zscore(M.mean(2))
    rng = np.random.default_rng(args.seed)
    beta = calibrate(args.target, M, Z, args.label_R, rng)
    rep = {"bank": args.bank, "returns": args.returns, "n_bank_states": len(forks), "continuations": int(M.shape[2]),
           "strata": dict(Counter(strata.tolist())), "n_states": args.n_states, "label_R": args.label_R,
           "label_draw": "without replacement" if M.shape[2] >= 2 * args.label_R else "with replacement",
           "states_with_unequal_truth": float(np.mean(M.mean(2).std(1) > 0)), "target": args.target,
           "beta_alt": beta, "check_gain": expected_gain(beta, M, Z, args.label_R, rng, 400), "B": args.B,
           "seed": args.seed,
           "alternative": simulate(beta, M, Z, strata, args.n_states, args.label_R, args.B, args.sims, rng),
           "null": simulate(0.0, M, Z, strata, args.n_states, args.label_R, args.B, args.sims, rng)}
    text = json.dumps(rep, indent=1)
    print(text)
    Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
