"""Hindsight alignment (HA), R-pilot reliability, bootstrap and the preregistered decision rule.

Definitions follow the Stage-1 preregistration:
- For a state with sibling returns G (mean of R continuations) and skill-induced shifts Delta,
  every pair with G_a != G_b scores 1 if sign(Delta_a - Delta_b) == sign(G_a - G_b), 0 if
  reversed, and 0.5 if |Delta_a - Delta_b| <= tol.
- HA averages pair scores within a state, then over states with at least one unequal-return pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

TIE_TOL = 1e-6


def state_pair_score(delta: Sequence[float], G: Sequence[float], tol: float = TIE_TOL) -> Optional[float]:
    """Mean pair score for one state, or None if all returns are tied."""
    delta, G = np.asarray(delta, float), np.asarray(G, float)
    scores = []
    for a in range(len(G)):
        for b in range(a + 1, len(G)):
            if G[a] == G[b]:
                continue
            dd = delta[a] - delta[b]
            if abs(dd) <= tol:
                scores.append(0.5)
            else:
                scores.append(1.0 if np.sign(dd) == np.sign(G[a] - G[b]) else 0.0)
    return float(np.mean(scores)) if scores else None


@dataclass
class HAResult:
    ha: float
    n_eligible: int
    n_states: int

    @property
    def eligible_fraction(self) -> float:
        return self.n_eligible / self.n_states if self.n_states else float("nan")


def hindsight_alignment(deltas: Sequence[Sequence[float]], Gs: Sequence[Sequence[float]], tol: float = TIE_TOL) -> HAResult:
    per_state = [state_pair_score(d, g, tol) for d, g in zip(deltas, Gs)]
    eligible = [s for s in per_state if s is not None]
    return HAResult(ha=float(np.mean(eligible)) if eligible else float("nan"), n_eligible=len(eligible), n_states=len(per_state))


def split_half_agreement(returns: Sequence[np.ndarray], R: int, rng: np.random.Generator) -> Dict[str, float]:
    """Ordering agreement between two disjoint blocks of R continuations per sibling.

    ``returns[f]`` is a K x M matrix with M >= 2R. For pairs untied in both halves, agreement is
    1 for matching signs and 0 otherwise; average within states, then across eligible states.
    Also returns coverage: the fraction of states with at least one pair untied in both halves.
    """
    per_state = []
    for mat in returns:
        mat = np.asarray(mat, float)
        if mat.shape[1] < 2 * R:
            raise ValueError(f"need at least {2 * R} continuations, got {mat.shape[1]}")
        cols = rng.permutation(mat.shape[1])
        g1, g2 = mat[:, cols[:R]].mean(1), mat[:, cols[R:2 * R]].mean(1)
        agree = []
        for a in range(len(g1)):
            for b in range(a + 1, len(g1)):
                d1, d2 = g1[a] - g1[b], g2[a] - g2[b]
                if d1 != 0 and d2 != 0:
                    agree.append(1.0 if np.sign(d1) == np.sign(d2) else 0.0)
        per_state.append(float(np.mean(agree)) if agree else None)
    eligible = [s for s in per_state if s is not None]
    return {"agreement": float(np.mean(eligible)) if eligible else float("nan"),
            "coverage": len(eligible) / len(per_state) if per_state else float("nan")}


def choose_R(returns: Sequence[np.ndarray], candidates=(4, 8, 16), seed: int = 42,
             min_agreement: float = 0.8, min_coverage: float = 0.5) -> Dict:
    """Smallest R meeting the preregistered reliability and coverage criteria (else 16, flagged)."""
    rng = np.random.default_rng(seed)
    table = {R: split_half_agreement(returns, R, rng) for R in candidates}
    for R in candidates:
        if table[R]["agreement"] >= min_agreement and table[R]["coverage"] >= min_coverage:
            return {"R": R, "reliable": True, "table": table}
    return {"R": max(candidates), "reliable": False, "table": table}


def _ha_vectorized(delta: np.ndarray, G: np.ndarray, tol: float) -> float:
    """HA for S states with equal K: delta, G are S x K arrays."""
    a, b = np.triu_indices(G.shape[1], k=1)
    dg, dd = G[:, a] - G[:, b], delta[:, a] - delta[:, b]
    eligible = dg != 0
    score = np.where(np.abs(dd) <= tol, 0.5, (np.sign(dd) == np.sign(dg)).astype(float))
    n = eligible.sum(1)
    per_state = np.where(n > 0, (score * eligible).sum(1) / np.maximum(n, 1), np.nan)
    return float(np.nanmean(per_state)) if np.any(n > 0) else float("nan")


def bootstrap_delta_ha(
    returns: Sequence[np.ndarray],
    deltas: Dict[str, Sequence[Sequence[float]]],
    strata: Sequence[str],
    chv_keys: Sequence[str],
    baseline_key: str,
    B: int = 10_000,
    seed: int = 0,
    tol: float = TIE_TOL,
) -> Dict:
    """Paired bootstrap of Delta_HA = mean_j HA(chv_j) - HA(baseline).

    Each draw resamples states with replacement within strata (dataset), then within each sampled
    state resamples continuation columns jointly across siblings; returns and pair eligibility are
    recomputed. All writers share the same resamples. Requires equal K and R across states (as in
    the preregistered audit bank).
    """
    rng = np.random.default_rng(seed)
    Rm = np.stack([np.asarray(m, float) for m in returns])  # S x K x R
    S, K, R = Rm.shape
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    keys = list(chv_keys) + [baseline_key]
    D = {k: np.asarray(deltas[k], float) for k in keys}  # S x K each

    def delta_ha(idx, cols):
        G = np.take_along_axis(Rm[idx], cols[:, None, :], axis=2).mean(2)
        ha = {k: _ha_vectorized(D[k][idx], G, tol) for k in keys}
        return float(np.mean([ha[k] for k in chv_keys]) - ha[baseline_key]), ha

    point, point_ha = delta_ha(np.arange(S), np.tile(np.arange(R), (S, 1)))
    draws = np.empty(B)
    for b in range(B):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        cols = rng.integers(0, R, size=(len(idx), R))
        draws[b], _ = delta_ha(idx, cols)
    per_seed = {k: point_ha[k] - point_ha[baseline_key] for k in chv_keys}
    return {"delta_ha": point, "ha": point_ha, "per_seed_diff": per_seed, "draws": draws}


def interval(draws: np.ndarray, level: float) -> tuple:
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))


def decide(boot: Dict, reliability_ok: bool, threshold: float = 0.08, equiv_margin: float = 0.03) -> str:
    """Preregistered Stage-1 decision rule."""
    d, draws, per_seed = boot["delta_ha"], boot["draws"], boot["per_seed_diff"]
    lo95, hi95 = interval(draws, 0.95)
    lo90, hi90 = interval(draws, 0.90)
    if any(np.isnan(v) for v in per_seed.values()) or np.isnan(d):
        return "inconclusive"
    if d >= threshold and all(v > 0 for v in per_seed.values()) and lo95 > 0:
        return "supported"
    if -equiv_margin < lo90 and hi90 < equiv_margin and reliability_ok:
        return "practical_equivalence"
    if hi95 < 0:
        return "evidence_of_harm"
    return "inconclusive"
