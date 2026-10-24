"""Amendment 6 of chv/CF_PLAN.md: routing vs execution diagnosis on held-out L0 states (no training).

  python -m chv.scripts.cf_6 measure --heldout eval/cf_l0_confirm/c_pi0.jsonl --model $PI0 --runs runs --out eval/cf_6
  python -m chv.scripts.cf_6 analyze --heldout eval/cf_l0_confirm/c_pi0.jsonl --eval eval --out eval/cf_6

measure: the fixed state sample (all 47 answer states, 150 search and 150 near-tie states, default_rng(6006)),
then for each executor (grpo_s17, distill_correct_s17, distill_fixed_s17) 6 type-forced repetitions per type;
the executor writes the content and continues the episode itself. Each executor's file is skipped when it
exists (a resubmitted job resumes). analyze: the frozen reading with the existing decision-token probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SAMPLE_SEED = 6006
N_SAMPLE = {"search": 150, "near_tie": 150}
SEED = 700_000
REPS = 6
EXEC_RUNS = {"grpo": "cf1b_grpo_s17", "dc": "cf5_distill_correct_s17", "df": "cf5_distill_fixed_s17"}
PROBS = {"grpo": "cf_4c/probs_grpo_s17.json", "dc": "cf_5/probs_distill_correct_s17.json",
         "df": "cf_5/probs_distill_fixed_s17.json"}
OBSERVED = {"grpo": "cf_1b/grpo_s17.json", "dc": "cf_5/distill_correct_s17.json", "df": "cf_5/distill_fixed_s17.json"}


def stratum(r) -> str:
    return "near_tie" if not r["decisive"] else r["correct"]


def sample_states(held):
    """The fixed sample: qid -> stratum, chosen before any measurement."""
    rng = np.random.default_rng(SAMPLE_SEED)
    out = {r["qid"]: "answer" for r in held if stratum(r) == "answer"}
    for k, n in N_SAMPLE.items():
        pool = sorted(r["qid"] for r in held if stratum(r) == k)
        out.update({q: k for q in sorted(rng.choice(pool, size=n, replace=False).tolist())})
    return out


def _held(args):
    return [json.loads(l) for l in Path(args.heldout).read_text().splitlines()]


def _measure(args):
    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.cf_1a import PolicyView
    from chv.scripts.cf_1b import adapter_sha256
    from chv.search_episode import Episode, EnvFactory
    from chv.type_value import measure_types, type_values

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    held = _held(args)
    strata = sample_states(held)
    sf = out / "states.json"
    if sf.exists():
        assert json.loads(sf.read_text()) == strata, "state sample changed"
    sf.write_text(json.dumps(strata, indent=0))
    print(json.dumps({k: sum(s == k for s in strata.values()) for k in ("answer", "search", "near_tie")}))
    by = {r["qid"]: r for r in held}
    qids = sorted(strata)
    states = [Episode.from_dict(by[q]["state"]) for q in qids]
    engine = VLLMPolicy(args.model, enable_lora=True)
    env = EnvFactory(args.search_url)
    for name, run in EXEC_RUNS.items():
        f = out / f"exec_{name}.jsonl"
        if f.exists():
            continue
        lora = str(Path(args.runs, run, "final", "actor"))
        m = measure_types(states, PolicyView(engine, lora), env, REPS, 1.0, SEED)
        recs = []
        for q, x in zip(qids, m):
            v, e = type_values(x, "f1"), type_values(x, "em")
            recs.append({"qid": q, "stratum": strata[q], "executor": name,
                         "V_answer": v["answer"], "V_search": v["search"], "EM_answer": e["answer"],
                         "EM_search": e["search"],
                         "type_ok": {t: sum(s["type_ok"] for s in x[t]) for t in x},
                         "steps": {t: float(np.mean([s["steps"] for s in x[t]])) for t in x}})
        f.write_text("".join(json.dumps(r) + "\n" for r in recs))
        meta = {"lora": lora, "lora_ids": {str(k): v for k, v in engine._lora_paths.items()},
                "adapter_sha256": adapter_sha256(lora)}
        (out / f"exec_{name}_meta.json").write_text(json.dumps(meta, indent=1))
        print(name, json.dumps(meta))


def _analyze(args):
    from chv.cf_6_analysis import analyze6

    out = Path(args.out)
    strata = json.loads((out / "states.json").read_text())
    assert strata == sample_states(_held(args))
    rows = [json.loads(l) for n in EXEC_RUNS for l in (out / f"exec_{n}.jsonl").read_text().splitlines()]
    probs = {n: {r["qid"]: r["p_answer_rel"] for r in json.loads(Path(args.eval, p).read_text())["heldout"]}
             for n, p in PROBS.items()}
    observed = {n: {r["qid"]: r["f1"] for r in json.loads(Path(args.eval, p).read_text())["heldout"]}
                for n, p in OBSERVED.items()}
    rep = analyze6(rows, probs, strata, observed)
    rep["type_ok"] = {n: {t: sum(r["type_ok"][t] for r in rows if r["executor"] == n) for t in ("answer", "search")}
                      for n in EXEC_RUNS}
    rep["adapters"] = {n: json.loads((out / f"exec_{n}_meta.json").read_text()) for n in EXEC_RUNS}
    rep["probs_adapters"] = {n: {k: v for k, v in json.loads(Path(args.eval, p).read_text()).items() if k != "heldout"}
                             for n, p in PROBS.items()}
    (out / "analysis.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("measure", "analyze"))
    for a in ("heldout", "model", "runs", "out", "eval"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    {"measure": _measure, "analyze": _analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
