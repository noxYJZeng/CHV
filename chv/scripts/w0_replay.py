"""W0 next-action replay (post-hoc diagnosis; W0 decision unchanged): does the executor follow the query in the
D-text guidance? A NEW replay sample: the original executed responses were not logged, and the same seeds do not
prove that the original actions are recovered.

  python -m chv.scripts.w0_replay generate --model $PI0 --runs runs --out eval/w0
  python -m chv.scripts.w0_replay analyze  --out eval/w0

generate: rebuilds the W0 D-text prompts and the W0 execute job list (all states x N_EXEC, same order, same
engine, sampling parameters and seed EXEC_SEED, so each request gets the same per-request seed
EXEC_SEED * 1_000_003 + index as in W0), generates the next action only, and saves the rows of the best-search
states. No retriever, no continuation, no returns.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from chv.scripts.w0 import EXEC_SEED, N_EXEC, TEMPERATURE

OUT_ROWS = "replay_dtext_best_search.jsonl"
OUT_REPORT = "replay_report.json"
_SEARCH = re.compile(r"<search>(.*?)</search>", re.S)


def raw_query(action: str) -> Optional[str]:
    """Text between the first <search> tags of the executed action, unmodified (no strip, case kept)."""
    m = _SEARCH.search(action or "")
    return m.group(1) if m else None


def norm(q: Optional[str]) -> Optional[str]:
    """Case and whitespace only."""
    return None if q is None else " ".join(q.lower().split())


def match(q: Optional[str], target: Optional[str]) -> Dict[str, bool]:
    if q is None or target is None:
        return {"raw": False, "norm": False}
    return {"raw": q == target, "norm": norm(q) == norm(target)}


def _generate(args):
    from chv.scorer import skill_prompt
    from chv.scripts.w0 import _engine, _texts
    from chv.search_episode import build_prompt
    from chv.tokens import POLICY_MAX_PROMPT_TOKENS, chat_prompt_ids
    from chv.type_value import action_type
    from chv.w0 import query_of
    from agent_system.environments.env_package.search.projection import search_projection

    out = Path(args.out)
    f = out / OUT_ROWS
    if f.exists():
        return
    rows, eps, bank, built, texts = _texts(out)
    prompts = []
    for ep, t in zip(eps, texts["dtext"]):
        prompts.append(skill_prompt(build_prompt(ep.q.question, ep.turns), t))
    jobs = [i for i in range(len(eps)) for _ in range(N_EXEC)]  # identical to w0._execute
    engine, pol = _engine(args)
    resp = [o[0] for o in pol.generate([prompts[i] for i in jobs], n=1, temperature=TEMPERATURE, seed=EXEC_SEED)]
    orig = {json.loads(l)["qid"]: json.loads(l)["execs"] for l in (out / "exec_dtext.jsonl").read_text().splitlines()}
    recs, rep_no = [], {}
    for j, (i, r) in enumerate(zip(jobs, resp)):
        k = rep_no[i] = rep_no.get(i, -1) + 1
        d = built[i]
        if d["best_type"] != "search":
            continue
        qid = rows[i]["qid"]
        action = search_projection([r])[0][0]
        target = query_of(bank[qid]["siblings"][d["best"]]["action"]) if d["source"] == "template" else None
        recs.append({"qid": qid, "data_source": rows[i]["data_source"], "rep": k, "job_index": j,
                     "seed": EXEC_SEED * 1_000_003 + j, "dtext_source": d["source"], "target_query": target,
                     "prompt": prompts[i],
                     "prompt_truncated": len(chat_prompt_ids(engine.tok, prompts[i], None)) > POLICY_MAX_PROMPT_TOKENS,
                     "response": r, "action": action, "type": action_type(r), "query": raw_query(action),
                     "orig_type": orig[qid][k]["type"]})
    f.write_text("".join(json.dumps(x) + "\n" for x in recs))
    (out / "replay_meta.json").write_text(json.dumps(
        {"lora": pol.lora, "lora_ids": {str(k): v for k, v in engine._lora_paths.items()}, "seed": EXEC_SEED,
         "temperature": TEMPERATURE, "n_exec": N_EXEC, "n_jobs_generated": len(jobs), "n_rows_saved": len(recs),
         "max_tokens": engine.max_tokens, "max_prompt_tokens": POLICY_MAX_PROMPT_TOKENS}, indent=1))
    print("replay rows", len(recs), flush=True)


def _boot_share(by_state: List[List[float]], n_boot: int = 10_000, seed: int = 0) -> Dict:
    """Pooled share over executions with a state-cluster bootstrap CI."""
    num = np.array([sum(x) for x in by_state], float)
    den = np.array([len(x) for x in by_state], float)
    keep = den > 0
    num, den = num[keep], den[keep]
    if not len(den):
        return {"n_states": 0, "n": 0}
    idx = np.random.default_rng(seed).integers(0, len(den), size=(n_boot, len(den)))
    b = num[idx].sum(1) / den[idx].sum(1)
    return {"share": float(num.sum() / den.sum()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])],
            "n": int(den.sum()), "n_states": int(len(den))}


def analyze(recs: List[Dict]) -> Dict:
    states: Dict[str, List[Dict]] = {}
    for r in recs:
        states.setdefault(r["qid"], []).append(r)
    S = list(states.values())
    rep = {"n_rows": len(recs), "n_states": len(S),
           "replay_search_share": _boot_share([[x["type"] == "search" for x in s] for s in S]),
           "original_search_share": _boot_share([[x["orig_type"] == "search" for x in s] for s in S]),
           "type_agreement_with_original_same_seed": _boot_share([[x["type"] == x["orig_type"] for x in s] for s in S]),
           "replay_type_counts": {t: sum(r["type"] == t for r in recs) for t in ("search", "answer", "invalid")},
           "prompt_truncated": sum(r["prompt_truncated"] for r in recs),
           "states_without_target_query": sorted({r["qid"] for r in recs if r["target_query"] is None})}
    T = [[x for x in s if x["target_query"] is not None] for s in S]
    for kind in ("raw", "norm"):
        rep[f"match_{kind}_all_executions"] = _boot_share(
            [[match(x["query"], x["target_query"])[kind] for x in s] for s in T])
        rep[f"match_{kind}_search_executions"] = _boot_share(
            [[match(x["query"], x["target_query"])[kind] for x in s if x["type"] == "search"] for s in T])
    return rep


def _analyze(args):
    out = Path(args.out)
    recs = [json.loads(l) for l in (out / OUT_ROWS).read_text().splitlines()]
    rep = analyze(recs)
    (out / OUT_REPORT).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("generate", "analyze"))
    for a in ("model", "runs", "out"):
        ap.add_argument(f"--{a}", default=None)
    args = ap.parse_args()
    {"generate": _generate, "analyze": _analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
