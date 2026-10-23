"""Amendment 4 of chv/CF_PLAN.md: 4a label recheck and 4b pilot analysis.

  python -m chv.scripts.cf_4 relabel --splits splits_cf_1b.json --questions .. --model $PI0 \
      --labels eval/cf_1b/labels_1b.json --heldout eval/cf_l0_confirm/c_pi0.jsonl --runs runs --out eval/cf_4
  python -m chv.scripts.cf_4 pilot   --runs runs --out eval/cf_4
  python -m chv.scripts.cf_4 probs   --heldout eval/cf_l0_confirm/c_pi0.jsonl --model $PI0 --runs runs --out eval/cf_4c
  python -m chv.scripts.cf_4 analyze4c --runs runs --out eval/cf_4c

4c (cond vs fixed, lambda = 0.1, 3 seeds x 30 updates): evaluation with chv.scripts.cf_1b evaluate into
eval/cf_4c/<arm>_s<seed>.json; the 1b grpo and pi_0 evaluations are linked in as the reference. probs: the
no-guidance next-token probability of the answer and search tags after "<" at every held-out L0 state, for
pi_0, the 1b grpo Actors and the 4c Actors in one engine (one LoRA id per adapter, recorded). analyze4c: the
frozen 1b analysis and decision, S1-S6 on every 4c run, and the probability report (not gated).

relabel: the answer-labelled L0 states (93 of cf_1b_train, 47 held-out of cf_l0_confirm). Type values of
pi_0 (fresh repetitions) and of the three 1b grpo Actors (runs/cf1b_grpo_s<seed>/final/actor), 6 type-forced
repetitions per type with the step-1a protocol; each policy also writes the query or answer and continues
the episode itself. pi_0 is re-measured so that the grpo - pi_0 difference is not confounded with the
selection of these states on pi_0's A half (regression to the mean).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RELABEL_SEED = 600_000
REPS = 6
PILOT_ARMS = ("cond", "fixed")
PILOT_SEED = 17
C_ARMS = ("cond", "fixed")
C_SEEDS = (17, 29, 43)


def c_adapters(runs: str) -> dict:
    """Policy name -> adapter path (None = pi_0) for the 4c probability measurement."""
    out = {"pi0": None}
    for s in C_SEEDS:
        out[f"grpo_s{s}"] = str(Path(runs, f"cf1b_grpo_s{s}", "final", "actor"))
    for a in C_ARMS:
        for s in C_SEEDS:
            out[f"{a}_s{s}"] = str(Path(runs, f"cf4c_{a}_s{s}", "final", "actor"))
    return out


def _states(args):
    from chv.scripts.build_bank import load_pool
    from chv.search_episode import Episode, new_episode

    labels = json.loads(Path(args.labels).read_text())
    _, pool, _ = load_pool(args.splits, args.questions, "cf_1b_train")
    out = [("train", q.qid, q.data_source, new_episode(q)) for q in pool if labels.get(q.qid) == "answer"]
    for l in Path(args.heldout).read_text().splitlines():
        r = json.loads(l)
        if r["decisive"] and r["correct"] == "answer":
            out.append(("heldout", r["qid"], r["data_source"], Episode.from_dict(r["state"])))
    return out


def _relabel(args):
    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.cf_1a import PolicyView
    from chv.search_episode import EnvFactory
    from chv.type_value import measure_types, type_values
    from chv.cf_4_analysis import GRPO_SEEDS, relabel_report

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st = _states(args)
    assert len({q for _, q, _, _ in st}) == len(st), "a state appears twice"
    print(json.dumps({s: sum(x[0] == s for x in st) for s in ("train", "heldout")}))
    engine = VLLMPolicy(args.model, enable_lora=True)
    env = EnvFactory(args.search_url)
    pols = {"pi0": None, **{f"grpo_s{s}": str(Path(args.runs, f"cf1b_grpo_s{s}", "final", "actor")) for s in GRPO_SEEDS}}
    rows = []
    for name, lora in pols.items():
        f = out / f"relabel_{name}.jsonl"
        if not f.exists():
            m = measure_types([x[3] for x in st], PolicyView(engine, lora), env, REPS, 1.0, RELABEL_SEED)
            recs = []
            for (sub, qid, src, _), x in zip(st, m):
                v = type_values(x)
                nat = [s["natural_type"] for t in x for s in x[t]]
                recs.append({"qid": qid, "subset": sub, "data_source": src, "policy": name,
                             "V_search": v["search"], "V_answer": v["answer"], "D_ans": v["answer"] - v["search"],
                             "natural_answer_share": float(np.mean([t == "answer" for t in nat])),
                             "force_failed": sum(not s["type_ok"] for t in x for s in x[t]),
                             "reps": sum(len(x[t]) for t in x)})
            f.write_text("".join(json.dumps(r) + "\n" for r in recs))
        rows += [json.loads(l) for l in f.read_text().splitlines()]
    rep = relabel_report(rows)
    rep["force_failed"] = {p: sum(r["force_failed"] for r in rows if r["policy"] == p) for p in pols}
    rep["reps"] = {p: sum(r["reps"] for r in rows if r["policy"] == p) for p in pols}
    (out / "relabel_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["decision"], indent=1))


def _pilot(args):
    from chv.cf_4_analysis import analyze_pilot_dir

    rep = analyze_pilot_dir({a: str(Path(args.runs, f"cf4_pilot_{a}_s{PILOT_SEED}")) for a in PILOT_ARMS})
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, "pilot_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["decision"], indent=1))


def _probs(args):
    from chv.cf_4_analysis import prob_record
    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.cf_1b import adapter_sha256
    from chv.search_episode import Episode, build_prompt
    from chv.tokens import POLICY_MAX_PROMPT_TOKENS, chat_prompt_ids

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    held = [json.loads(l) for l in Path(args.heldout).read_text().splitlines()]
    if args.limit:  # smoke test only
        held = held[:int(args.limit)]
    engine = VLLMPolicy(args.model, enable_lora=True)
    tok = engine.tok
    ids_s = tok("<search>", add_special_tokens=False)["input_ids"]
    ids_a = tok("<answer>", add_special_tokens=False)["input_ids"]
    lt = tok("<", add_special_tokens=False)["input_ids"]
    assert len(lt) == 1 and ids_s[0] == ids_a[0] == lt[0] and ids_s[1] != ids_a[1], (ids_s, ids_a, lt)
    base = []
    for r in held:
        ep = Episode.from_dict(r["state"])
        base.append(chat_prompt_ids(tok, build_prompt(ep.q.question, ep.turns), None)[-POLICY_MAX_PROMPT_TOKENS:] + lt)
    seqs = [b + [ids_s[1]] for b in base] + [b + [ids_a[1]] for b in base]
    meta = {}
    pols = json.loads(args.adapters) if args.adapters else c_adapters(args.runs)  # {name: path or null}
    if args.only:
        pols = {k: v for k, v in pols.items() if k in args.only.split(",")}
    for name, lora in pols.items():
        f = out / f"probs_{name}.json"
        if f.exists():
            continue
        lps = engine.last_token_logprobs(seqs, lora_path=lora)
        n = len(base)
        rows = [{"qid": r["qid"], "data_source": r["data_source"], "decisive": r["decisive"], "label": r["correct"],
                 **prob_record(lps[i], lps[n + i])} for i, r in enumerate(held)]
        meta[name] = {"lora": lora, "lora_ids": {str(k): v for k, v in engine._lora_paths.items()},
                      "adapter_sha256": adapter_sha256(lora)}
        f.write_text(json.dumps({**meta[name], "heldout": rows}))
        print(name, json.dumps(meta[name]))


def _analyze4c(args):
    from chv.cf_1b_analysis import analyze_dir
    from chv.cf_4_analysis import pilot_report, probs_report

    out = Path(args.out)
    rep = analyze_dir(str(out))
    rep["stability"] = {f"{a}_s{s}": pilot_report([json.loads(l) for l in
                                                   Path(args.runs, f"cf4c_{a}_s{s}", "log.jsonl").read_text().splitlines()], a)
                        for a in C_ARMS for s in C_SEEDS}
    rep["stability_all"] = all(r["stable"] for r in rep["stability"].values())
    probs = {}
    for name in c_adapters(args.runs):
        f = out / f"probs_{name}.json"
        if f.exists():
            probs.setdefault(name.split("_s")[0], []).append(json.loads(f.read_text()))
    rep["probs"] = probs_report(probs)
    rep["adapters"] = {f.stem: {k: v for k, v in json.loads(f.read_text()).items() if k not in ("heldout", "dev")}
                       for f in sorted(out.glob("*.json")) if f.stem not in ("analysis",) and not f.stem.startswith("probs")}
    (out / "analysis.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"decision": rep["decision"], "stability_all": rep["stability_all"]}, indent=1))


def _analyze5(args):
    from chv.cf_5_analysis import analyze5

    rep = analyze5(args.runs, args.out)
    Path(args.out, "analysis.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("relabel", "pilot", "probs", "analyze4c", "analyze5"))
    for a in ("splits", "questions", "model", "labels", "heldout", "runs", "out", "only", "limit", "adapters"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    {"relabel": _relabel, "pilot": _pilot, "probs": _probs, "analyze4c": _analyze4c, "analyze5": _analyze5}[args.cmd](args)


if __name__ == "__main__":
    main()
