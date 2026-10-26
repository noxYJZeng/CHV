"""X1 of chv/WRITER_PLAN.md (frozen 2026-10-25): exploratory single-seed writer trial on development data.

A writer (its own LoRA on pi_0) reads an L1 state and the masked A table of that state and writes a local advice.
The frozen W0 executor takes the advice as SEED's teacher prompt for its next action only and then continues
without guidance. This module holds the pure parts: masked A table, writer prompt, advice parsing, leak filter,
seeds, the shared state schedule and the development analysis.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from chv.w0 import _norm, leaks, query_of, sibling_type

MAX_ADVICE_TOKENS = 64
MAX_NEW_TOKENS = 96
UPDATES, STATES_PER_UPDATE, M, E = 40, 32, 4, 4
TRAIN_EXEC_SEED = 900_000_000  # base of the paired training executor seeds (disjoint from the A / dev schemes)
SEED_STRIDE = 16  # >= max turns + 1 requests per execution
HIDDEN = "search (query hidden)"
ANSWER = "answer now"

WRITER_TEMPLATE = """You advise a search agent at its current step. The agent answers a question by issuing <search> queries to a Wikipedia retriever (top 3 documents) and finally gives an <answer>.

Question: {question}

What the agent has done so far:
{history}

Trial results from this exact state (each row: the next action tried, how many of 8 trials chose it, and the mean F1 of the final answers of continuations after it; answer texts are hidden):
{table}

Write one short advice (at most 64 tokens) for the agent's next step in this state. Focus on what to search for next and how to phrase the query, or on whether the retrieved evidence already suffices to answer. Do not state or guess the final answer.

Return ONLY valid JSON:
{{"advice": "string"}}
"""


def norm_query(q: str) -> str:
    """Case and whitespace only (the deduplication key of search rows)."""
    return " ".join(q.lower().split())


def a_table(actions: Sequence[str], f1_A: Sequence[Sequence[float]], candidates: Sequence[str], visible: str) -> Dict:
    """Masked A table of one state.

    actions / f1_A: per sibling, its executed action and its A-half continuation F1s. candidates: gold aliases and
    every continuation answer of the state (leak candidates). All answer siblings merge into one row; search
    siblings aggregate by normalised query; leaking queries merge into one hidden row; invalid siblings are left
    out. Mean F1 = mean over all continuations of a row (count-weighted over siblings)."""
    rows: Dict[str, Dict] = {}
    n_invalid = 0
    for a, r in zip(actions, f1_A):
        t = sibling_type(a)
        if t == "invalid" or not len(r):
            n_invalid += 1
            continue
        if t == "answer":
            key, label, q = ANSWER, ANSWER, None
        else:
            q = query_of(a) or ""
            if not q or leaks(q, candidates, visible):
                key, label, q = HIDDEN, HIDDEN, None
            else:
                key, label = "q:" + norm_query(q), None
        row = rows.setdefault(key, {"kind": "answer" if t == "answer" else "search", "query": q, "label": label,
                                    "count": 0, "f1": []})
        row["count"] += 1
        row["f1"] += list(r)
    out = []
    for row in rows.values():
        out.append({"kind": row["kind"], "query": row["query"], "label": row["label"], "count": row["count"],
                    "mean_f1": float(np.mean(row["f1"]))})
    out.sort(key=lambda x: (-x["mean_f1"], -x["count"]))
    return {"rows": out, "n_invalid": n_invalid}


def table_text(rows: Sequence[Dict]) -> str:
    lines = []
    for r in rows:
        what = f'search "{r["query"]}"' if r["query"] is not None else r["label"]
        lines.append(f"- {what}: chosen in {r['count']} of 8 trials, mean F1 {r['mean_f1']:.2f}")
    return "\n".join(lines) if lines else "- (no valid trial)"


def history_text(turns: Sequence[Dict]) -> str:
    """The executor's memory lines of the state (projected actions and observations)."""
    return "\n".join(f"Step {j + 1}: {t['action']} {t['information']}" for j, t in enumerate(turns))


def writer_prompt(question: str, turns: Sequence[Dict], rows: Sequence[Dict]) -> str:
    return WRITER_TEMPLATE.format(question=question, history=history_text(turns), table=table_text(rows))


_JSON = re.compile(r"\{.*\}", re.S)


def parse_advice(raw: str) -> Optional[str]:
    """The advice string of the first JSON object in ``raw`` (thinking blocks dropped); None if invalid."""
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    a = d.get("advice") if isinstance(d, dict) else None
    return a.strip() if isinstance(a, str) and a.strip() else None


def check_advice(raw: str, n_tokens, candidates: Sequence[str], visible: str) -> Dict:
    """status: ok / parse / long / leak. ``n_tokens(text)`` counts tokens with the pi_0 tokenizer."""
    a = parse_advice(raw)
    if a is None:
        return {"advice": None, "status": "parse"}
    if n_tokens(a) > MAX_ADVICE_TOKENS:
        return {"advice": None, "status": "long", "text": a}
    if leaks(a, candidates, visible):
        return {"advice": None, "status": "leak", "text": a}
    return {"advice": a, "status": "ok"}


def schedule(n_states: int, updates: int = UPDATES, per: int = STATES_PER_UPDATE, seed: int = 17) -> List[List[int]]:
    """Shared CHV / SFT-continue state schedule: concatenated seeded permutations cut into update batches."""
    rng = np.random.default_rng(seed)
    order: List[int] = []
    while len(order) < updates * per:
        order += [int(x) for x in rng.permutation(n_states)]
    return [order[u * per:(u + 1) * per] for u in range(updates)]


def exec_seed(update: int, slot: int, e: int) -> int:
    """Base seed of execution e of every advice of state slot ``slot`` in update ``update`` (paired across the M
    advices). Request s of that execution (s = 0 the first action) uses base + s."""
    return TRAIN_EXEC_SEED + ((update * STATES_PER_UPDATE + slot) * E + e) * SEED_STRIDE


def sft_permutations(n: int, epochs: int = 2, seed: int = 17) -> List[int]:
    rng = np.random.default_rng(seed)
    return [int(x) for _ in range(epochs) for x in rng.permutation(n)]


# ------------------------------------------------------------------------------------------- analysis
ARMS = ("none", "dtext", "s0", "chv", "sftc")
COMPARISONS = (("chv", "none"), ("chv", "sftc"), ("chv", "s0"), ("chv", "dtext"), ("sftc", "none"), ("s0", "none"),
               ("dact", "chv"))


def _boot(d: np.ndarray, n_boot: int, seed: int = 0) -> Dict:
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0}
    b = d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": int(len(d))}


def analyze(rows: List[Dict], n_boot: int = 10_000) -> Dict:
    """rows: one per development state with best_type and, per metric m in (f1, em), m_<arm> (mean over the 8
    executions; arm in ARMS) and m_dact."""
    subsets = {"all": lambda r: True, "best_search": lambda r: r["best_type"] == "search",
               "best_answer": lambda r: r["best_type"] == "answer"}
    rep: Dict = {}
    for m in ("f1", "em"):
        rep[m] = {"levels": {a: float(np.nanmean([r[f"{m}_{a}"] for r in rows])) for a in ARMS + ("dact",)},
                  "comparisons": {}}
        for a, b in COMPARISONS:
            rep[m]["comparisons"][f"{a}-{b}"] = {
                s: _boot(np.array([r[f"{m}_{a}"] - r[f"{m}_{b}"] for r in rows if keep(r)], float), n_boot)
                for s, keep in subsets.items()}
    c = rep["f1"]["comparisons"]
    g1, g2 = c["chv-none"]["all"], c["chv-sftc"]["all"]
    go = g1["ci95"][0] > 0 and g2["ci95"][0] > 0
    rep["decision"] = {
        "draft_confirmation": bool(go), "chv-none": g1, "chv-sftc": g2,
        "rule": "development F1 over all states: CHV - none and CHV - SFT-continue, both 95% CI lower bound > 0 -> "
                "draft a frozen confirmation design for user approval; otherwise stop at budget",
        "scope": "exploratory, single writer seed (17), development states already opened; not confirmatory"}
    rep["n_states"] = len(rows)
    return rep
