"""W0 of chv/WRITER_PLAN.md (frozen before the run): direct-use guidance at L1 with the frozen Group-1 grpo s17
executor, on v2_reserve. No writer, no training.

  python -m chv.scripts.w0 states  --splits splits_v2.json --questions .. --model $PI0 --runs runs --out eval/w0
  python -m chv.scripts.w0 bank    --model $PI0 --runs runs --out eval/w0
  python -m chv.scripts.w0 execute --model $PI0 --runs runs --out eval/w0
  python -m chv.scripts.w0 analyze --out eval/w0

states: an L1 state (after the first retrieval of a natural rollout whose first action is a search, up to 4
rollouts) for every v2_reserve question; questions without one are recorded, not replaced. bank: K = 8 natural
siblings per state, A half R = 8 and disjoint B half R = 8 continuations. execute: 8 executions per state under
none / D-text / generic / shuffled D-text. Each step resumes from its file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXECUTOR_RUN = "stage2_grpo_s17"  # Group 1, grpo, seed 17, 100 updates (final == update_100)
POOL = "v2_reserve"
L1_TRIES = 4
K, R = 8, 8
N_EXEC = 8
STATE_SEED, BANK_SEED, EXEC_SEED, SHUFFLE_SEED = 790_000, 800_000, 810_000, 8008
TEMPERATURE = 1.0


def _executor(args) -> str:
    return str(Path(args.runs, EXECUTOR_RUN, "final", "actor"))


def _engine(args):
    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.cf_1a import PolicyView

    engine = VLLMPolicy(args.model, enable_lora=True)
    return engine, PolicyView(engine, _executor(args))


def _states(args):
    from chv.scripts.build_bank import load_pool
    from chv.search_episode import EnvFactory, new_episode, prefix, run_episodes

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "states.jsonl"
    if f.exists():
        return
    _, qs, _ = load_pool(args.splits, args.questions, POOL)
    engine, pol = _engine(args)
    env = EnvFactory(args.search_url)
    found, pending = {}, list(range(len(qs)))
    for attempt in range(L1_TRIES):
        eps = run_episodes([new_episode(qs[i]) for i in pending], pol, env, temperature=TEMPERATURE,
                           seed=STATE_SEED + 1_000 * attempt)
        still = []
        for i, ep in zip(pending, eps):
            if len(ep.turns) > 1 and ep.turns[0].action.startswith("<search>"):
                found[i] = prefix(ep, 1)
            else:
                still.append(i)
        pending = still
        if not pending:
            break
    f.write_text("".join(json.dumps({"qid": qs[i].qid, "data_source": qs[i].data_source,
                                     "state": found[i].to_dict()}) + "\n" for i in sorted(found)))
    (out / "unavailable.json").write_text(json.dumps([{"qid": qs[i].qid, "data_source": qs[i].data_source}
                                                      for i in pending]))
    from chv.scripts.cf_1b import adapter_sha256
    (out / "executor_meta.json").write_text(json.dumps(
        {"lora": _executor(args), "adapter_sha256": adapter_sha256(_executor(args)),
         "lora_ids": {str(k): v for k, v in engine._lora_paths.items()}, "search_url": args.search_url,
         "topk": 3, "max_turns": env.max_turns if hasattr(env, "max_turns") else None, "temperature": TEMPERATURE},
        indent=1))
    print("states", len(found), "unavailable", len(pending), flush=True)


def _load_states(out: Path):
    from chv.search_episode import Episode

    rows = [json.loads(l) for l in (out / "states.jsonl").read_text().splitlines()]
    return rows, [Episode.from_dict(r["state"]) for r in rows]


def _bank(args):
    from chv.fork import build_forks, final_answer
    from chv.returns import f1_score
    from chv.search_episode import EnvFactory
    from chv.type_value import golds

    out = Path(args.out)
    f = out / "bank.jsonl"
    if f.exists():
        return
    rows, eps = _load_states(out)
    _, pol = _engine(args)
    forks = build_forks(eps, [len(e.turns) for e in eps], pol, EnvFactory(args.search_url), K, R, BANK_SEED,
                        outcome_R=R, temperature=TEMPERATURE)
    recs = []
    for r, ep, fk in zip(rows, eps, forks):
        g = golds(ep)
        sibs = []
        for s in fk.siblings:
            sibs.append({"response": s.response, "action": s.action, "em_A": s.returns, "em_B": s.outcome_returns,
                         "f1_A": [f1_score(a, g) for a in s.answers[:R]], "f1_B": [f1_score(a, g) for a in s.answers[R:]],
                         "answers": s.answers, "env_steps": s.env_steps})
        recs.append({"qid": r["qid"], "data_source": r["data_source"], "prompt": fk.prompt, "siblings": sibs})
    f.write_text("".join(json.dumps(x) + "\n" for x in recs))
    print("bank", len(recs), flush=True)


def _texts(out: Path):
    from chv.type_value import golds
    from chv.w0 import GENERIC, dtext, shuffle_within

    rows, eps = _load_states(out)
    bank = {json.loads(l)["qid"]: json.loads(l) for l in (out / "bank.jsonl").read_text().splitlines()}
    built = []
    for r, ep in zip(rows, eps):
        b = bank[r["qid"]]
        sib = b["siblings"]
        answers = [a for s in sib for a in s["answers"]]
        built.append(dtext([s["action"] for s in sib], [s["f1_A"] for s in sib], golds(ep), answers, b["prompt"]))
    shuffled = shuffle_within([d["text"] for d in built], [r["data_source"] for r in rows], SHUFFLE_SEED)
    return rows, eps, bank, built, {"dtext": [d["text"] for d in built], "generic": [GENERIC] * len(rows),
                                    "shuffled": shuffled, "none": [None] * len(rows)}


def _execute(args):
    from chv.scorer import skill_prompt
    from chv.search_episode import EnvFactory, build_prompt
    from chv.type_value import action_type, continue_with

    out = Path(args.out)
    rows, eps, _, built, texts = _texts(out)
    (out / "guidance.json").write_text(json.dumps({"built": built, **texts}))
    _, pol = _engine(args)
    env = EnvFactory(args.search_url)
    for cond in ("none", "dtext", "generic", "shuffled"):
        f = out / f"exec_{cond}.jsonl"
        if f.exists():
            continue
        prompts = []
        for ep, t in zip(eps, texts[cond]):
            p = build_prompt(ep.q.question, ep.turns)
            prompts.append(skill_prompt(p, t) if t else p)
        jobs = [i for i in range(len(eps)) for _ in range(N_EXEC)]
        resp = [o[0] for o in pol.generate([prompts[i] for i in jobs], n=1, temperature=TEMPERATURE, seed=EXEC_SEED)]
        rets = continue_with([eps[i] for i in jobs], resp, pol, env, TEMPERATURE, EXEC_SEED + 2)
        per = [[] for _ in eps]
        for i, rp, x in zip(jobs, resp, rets):
            per[i].append({"type": action_type(rp), "f1": x["f1"], "em": x["em"], "steps": x["steps"]})
        f.write_text("".join(json.dumps({"qid": r["qid"], "execs": p}) + "\n" for r, p in zip(rows, per)))
        print("exec", cond, flush=True)


def _analyze(args):
    from chv.w0 import analyze

    out = Path(args.out)
    rows, eps, bank, built, _ = _texts(out)
    ex = {c: {json.loads(l)["qid"]: json.loads(l)["execs"] for l in (out / f"exec_{c}.jsonl").read_text().splitlines()}
          for c in ("none", "dtext", "generic", "shuffled")}
    recs = []
    for r, d in zip(rows, built):
        q = r["qid"]
        x = {"qid": q, "data_source": r["data_source"], "best_type": d["best_type"], "dtext_source": d["source"]}
        sib = bank[q]["siblings"]
        for m in ("f1", "em"):
            for c in ex:
                x[f"{m}_{c}"] = float(np.mean([e[m] for e in ex[c][q]]))
            x[f"{m}_dact"] = float(np.mean(sib[d["best"]][f"{m}_B"])) if d["best"] is not None else float("nan")
        x["next_type"] = {c: {t: sum(e["type"] == t for e in ex[c][q]) for t in ("search", "answer", "invalid")}
                          for c in ex}
        recs.append(x)
    rep = analyze(recs)
    rep["next_action_share"] = {c: {t: float(np.mean([x["next_type"][c][t] / N_EXEC for x in recs]))
                                    for t in ("search", "answer", "invalid")} for c in ex}
    rep["sibling_type_share"] = {t: float(np.mean([sum((s["action"] or "").lstrip().startswith(f"<{t}>")
                                                       for s in bank[x["qid"]]["siblings"]) / K for x in recs]))
                                 for t in ("search", "answer")}
    a = np.array([np.mean(s["f1_A"]) for x in recs for s in bank[x["qid"]]["siblings"]])
    b = np.array([np.mean(s["f1_B"]) for x in recs for s in bank[x["qid"]]["siblings"]])
    rep["split_half_corr_sibling_f1"] = float(np.corrcoef(a, b)[0, 1])
    rep["unavailable"] = len(json.loads((out / "unavailable.json").read_text()))
    rep["executor"] = json.loads((out / "executor_meta.json").read_text())
    (out / "state_rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    (out / "analysis.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("states", "bank", "execute", "analyze"))
    for a in ("splits", "questions", "model", "runs", "out"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    {"states": _states, "bank": _bank, "execute": _execute, "analyze": _analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
