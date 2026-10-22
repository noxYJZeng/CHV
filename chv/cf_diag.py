"""Where the step-1b signed term acts (chv/CF_PLAN.md, Amendment 4, step 4b).

The action type of a response is decided at its first ``<search>`` or ``<answer>`` tag (SEED's projection
keeps exactly one tag in a valid action). The *decision token* is the response token that covers the first
character of the tag name ("s" / "a"): the first token at which a search and an answer response differ.

For each guided row, delta = log pi_old(token | guided prompt) - log pi_old(token | plain prompt) per
response token. If the guidance pushes toward its type, delta at the decision token is > 0 when the sampled
response has the guided type and < 0 when it has the other type ("aligned").
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

_TAG = re.compile(r"<(search|answer)>", re.IGNORECASE)


def decision_char(response: str) -> Optional[int]:
    """Index of the first character of the first action tag's name, or None if there is no tag."""
    m = _TAG.search(response)
    return m.start(1) if m else None


def decision_index(tok, response: str) -> Optional[int]:
    """Index (in ``PolicyModel.response_ids``) of the decision token, or None."""
    c = decision_char(response)
    if c is None:
        return None
    enc = tok(response, add_special_tokens=False, return_offsets_mapping=True)
    for k, (a, b) in enumerate(enc["offset_mapping"]):
        if a <= c < b:
            return k
    return None


def row_diag(delta: Sequence[float], dec: Optional[int], chosen: str, guide: str, lam: float) -> Dict:
    """One guided row. ``delta`` per response token; ``chosen`` = executed action type; ``guide`` = guided type."""
    d = np.asarray(delta, float)
    aux = lam * np.clip(d, -1.0, 1.0)
    r = {"guide": guide, "chosen": chosen, "found": dec is not None and 0 <= dec < len(d),
         "aux_abs_total": float(np.abs(aux).sum()), "abs_delta_mean": float(np.abs(d).mean()) if len(d) else 0.0}
    if r["found"]:
        x = float(d[dec])
        other = np.delete(d, dec)
        r.update(delta_dec=x, aux_dec=float(aux[dec]), abs_delta_other_mean=float(np.abs(other).mean()) if len(other) else 0.0,
                 aligned=(x > 0) == (chosen == guide))
    return r


def summarize_rows(rows: List[Dict], min_abs: float = 1e-3) -> Dict:
    """Aggregates over guided rows, split by guided type. ``aligned_share`` uses rows with |delta_dec| > min_abs."""
    out = {"n_guided": len(rows)}
    valid = [r for r in rows if r["chosen"] in ("search", "answer")]
    out["n_valid"] = len(valid)
    out["coverage"] = float(np.mean([r["found"] for r in valid])) if valid else float("nan")
    for g in ("search", "answer"):
        rs = [r for r in valid if r["guide"] == g and r["found"]]
        sig = [r for r in rs if abs(r["delta_dec"]) > min_abs]
        tot = sum(r["aux_abs_total"] for r in rs)
        out[g] = {
            "n": len(rs),
            "chose_guided_share": float(np.mean([r["chosen"] == g for r in rs])) if rs else float("nan"),
            "n_signal": len(sig),
            "aligned_share": float(np.mean([r["aligned"] for r in sig])) if sig else float("nan"),
            "abs_delta_dec_mean": float(np.mean([abs(r["delta_dec"]) for r in rs])) if rs else float("nan"),
            "abs_delta_dec_median": float(np.median([abs(r["delta_dec"]) for r in rs])) if rs else float("nan"),
            "abs_delta_other_mean": float(np.mean([r["abs_delta_other_mean"] for r in rs])) if rs else float("nan"),
            "delta_dec_chose_guided": float(np.mean([r["delta_dec"] for r in rs if r["chosen"] == g]))
            if any(r["chosen"] == g for r in rs) else float("nan"),
            "delta_dec_chose_other": float(np.mean([r["delta_dec"] for r in rs if r["chosen"] != g]))
            if any(r["chosen"] != g for r in rs) else float("nan"),
            "aux_mass_dec_share": float(sum(abs(r["aux_dec"]) for r in rs) / tot) if tot > 0 else float("nan"),
        }
    return out
