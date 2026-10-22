"""Amendment 4 of chv/CF_PLAN.md: 4a label recheck and 4b pilot analysis.

  python -m chv.scripts.cf_4 relabel --splits splits_cf_1b.json --questions .. --model $PI0 \
      --labels eval/cf_1b/labels_1b.json --heldout eval/cf_l0_confirm/c_pi0.jsonl --runs runs --out eval/cf_4
  python -m chv.scripts.cf_4 pilot   --runs runs --out eval/cf_4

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("relabel", "pilot"))
    for a in ("splits", "questions", "model", "labels", "heldout", "runs", "out"):
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    args = ap.parse_args()
    {"relabel": _relabel, "pilot": _pilot}[args.cmd](args)


if __name__ == "__main__":
    main()
