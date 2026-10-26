"""Stage-2 policy evaluation: fixed test panels, per-question EM, paired comparison of two runs.

Panels: at most ``per_source`` questions per Search-R1 test set (NQ, TriviaQA, PopQA, HotpotQA,
2Wiki, MuSiQue, Bamboogle), IDs fixed with seed 42 before training. Macro EM averages the per-dataset
EM. Two runs are compared with a paired bootstrap that resamples questions within each dataset; a
90% interval inside (-1, 1) EM point supports practical equivalence.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from chv.splits import _to_list


def make_test_panels(test_parquet: str, per_source: Optional[int] = 1000, seed: int = 42) -> Dict[str, List[Dict]]:
    """``per_source=None``: every record of every test set (the SEED / Search-R1 full evaluation, 51,713)."""
    df = pd.read_parquet(test_parquet)
    rng = np.random.default_rng(seed)
    panels = {}
    for src in sorted(df["data_source"].unique()):
        sub = df[df["data_source"] == src]
        take = (list(range(len(sub))) if per_source is None else
                sorted(rng.choice(len(sub), size=min(per_source, len(sub)), replace=False).tolist()))
        rows = []
        for i in take:
            r = sub.iloc[i]
            extra = r["extra_info"]
            rows.append({"qid": f"{src}-test-{extra.get('index', i)}", "question": extra.get("question"),
                         "ground_truth": _to_list(r["reward_model"]["ground_truth"]), "data_source": str(src)})
        panels[str(src)] = rows
    return panels


def macro_em(results: Dict[str, Dict[str, float]]) -> float:
    """``results[source][qid] = EM``."""
    return 100.0 * float(np.mean([np.mean(list(v.values())) for v in results.values()]))


def paired_bootstrap(a: Dict[str, Dict[str, float]], b: Dict[str, Dict[str, float]], B: int = 10_000,
                     seed: int = 0) -> Dict:
    """Macro-EM difference a - b (EM points) with question resampling within each dataset."""
    rng = np.random.default_rng(seed)
    srcs = sorted(set(a) & set(b))
    pairs = {s: (np.array([a[s][q] for q in sorted(a[s]) if q in b[s]]),
                 np.array([b[s][q] for q in sorted(a[s]) if q in b[s]])) for s in srcs}
    point = 100.0 * np.mean([x.mean() - y.mean() for x, y in pairs.values()])
    draws = np.empty(B)
    for i in range(B):
        diffs = []
        for x, y in pairs.values():
            idx = rng.integers(0, len(x), len(x))
            diffs.append(x[idx].mean() - y[idx].mean())
        draws[i] = 100.0 * np.mean(diffs)
    lo90, hi90 = np.quantile(draws, [0.05, 0.95])
    lo95, hi95 = np.quantile(draws, [0.025, 0.975])
    verdict = ("practical_equivalence" if -1 < lo90 and hi90 < 1 else
               "a_better" if lo95 > 0 else "b_better" if hi95 < 0 else "inconclusive")
    return {"diff": float(point), "ci90": [float(lo90), float(hi90)], "ci95": [float(lo95), float(hi95)],
            "verdict": verdict}
