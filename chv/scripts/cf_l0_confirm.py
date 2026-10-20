"""Step 1a-L0 confirmation of chv/CF_PLAN.md: pi_0 at L0 on new questions, with a fixed search text.

  python -m chv.scripts.cf_l0_confirm --splits_v2 splits_v2.json --splits_cf splits_cf.json \
      --splits_out splits_cf_l0.json --questions questions.jsonl --model $PI0 --out_dir eval/cf_l0_confirm

Creates ``splits_cf_l0.json`` once (pool ``cf_l0_confirm``: 500 NQ + 500 HotpotQA from the training pool,
Group-1-drawn questions excluded, removed from train). Same measurement as step 1a (type-forced A / B
halves, decisive |D_A| >= 0.2, shuffled within cell), and C runs four conditions: none and fixed (the
search text at every state) on all states, correct and shuffled on decisive states, 8 executions each.
Where the correct text is the search text, "correct" reuses the "fixed" executions (paired evaluation).
Phase files make a resubmitted job resume. The frozen decision is ``type_value.l0_confirm_decision``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from chv.scripts.cf_1a import N_GUIDANCE, REPS_PER_HALF, TEMPERATURE, PolicyView, _read, _write
from chv.search_episode import Episode, EnvFactory, Question, new_episode
from chv.type_value import TYPES, assign_guidance, full_report, l0_confirm_decision, measure_guidance, measure_types

POOL = "cf_l0_confirm"
SEED = 300_000  # disjoint from step 1a (100_000 / 200_000 bases)


def run_l0(name: str, policy, env_factory, questions: List[Question], out: Path, seed: int = SEED) -> List[Dict]:
    f_states, f_ab, f_c = out / f"states_{name}.jsonl", out / f"ab_{name}.jsonl", out / f"c_{name}.jsonl"
    if not f_states.exists():
        _write(f_states, [{"state_id": f"{name}|{q.qid}|L0", "qid": q.qid, "data_source": q.data_source,
                           "policy": name, "layer": 0, "state": new_episode(q).to_dict()} for q in questions])
    recs = _read(f_states)
    states = [Episode.from_dict(r["state"]) for r in recs]
    if not f_ab.exists():
        m = measure_types(states, policy, env_factory, 2 * REPS_PER_HALF, TEMPERATURE, seed + 10_000)
        for r, x in zip(recs, m):
            r["A"] = {t: x[t][:REPS_PER_HALF] for t in TYPES}
            r["B"] = {t: x[t][REPS_PER_HALF:] for t in TYPES}
        _write(f_ab, recs)
    recs = _read(f_ab)
    assign_guidance(recs, seed=2027)
    if not f_c.exists():
        jobs = [(i, g) for i in range(len(recs)) for g in ("none", "fixed")]
        # paired evaluation: where the correct text is the fixed search text, "correct" reuses the fixed
        # executions (independent of the A half), so correct - fixed is exactly 0 on those states
        jobs += [(i, g) for i, r in enumerate(recs) if r["decisive"] for g in ("correct", "shuffled")
                 if not (g == "correct" and r["correct"] == "search")]
        guidance = [None if g == "none" else ("search" if g == "fixed" else recs[i][g]) for i, g in jobs]
        res = measure_guidance([states[i] for i, _ in jobs], guidance, policy, env_factory, N_GUIDANCE, TEMPERATURE,
                               seed + 20_000)
        for r in recs:
            r["C"] = {}
        for (i, g), x in zip(jobs, res):
            recs[i]["C"][g] = x
        for r in recs:
            r["correct_shares_fixed"] = bool(r["decisive"] and r["correct"] == "search")
            if r["correct_shares_fixed"]:
                r["C"]["correct"] = r["C"]["fixed"]
        _write(f_c, recs)
    return _read(f_c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits_v2", required=True)
    ap.add_argument("--splits_cf", required=True)
    ap.add_argument("--splits_out", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--model", required=True, help="pi_0")
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_per_source", type=int, default=500)
    args = ap.parse_args()

    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.build_bank import load_pool
    from chv.splits_cf import make_l0_confirm, stage2_drawn

    if not Path(args.splits_out).exists():
        _, v2_train, qs = load_pool(args.splits_v2, args.questions, "train")  # Stage2Trainer's order
        cf = json.loads(Path(args.splits_cf).read_text())
        sp = make_l0_confirm(cf, {k: q.data_source for k, q in qs.items()}, stage2_drawn([q.qid for q in v2_train]))
        Path(args.splits_out).write_text(json.dumps(sp))
    sp = json.loads(Path(args.splits_out).read_text())
    cf = json.loads(Path(args.splits_cf).read_text())
    used = {q for k, v in cf["pools"].items() if k != "train" for q in v}
    assert not used & set(sp["pools"][POOL]), "confirmation pool overlaps an existing pool"
    _, pool, _ = load_pool(args.splits_out, args.questions, POOL)
    questions = [q for s in ("nq", "hotpotqa") for q in [x for x in pool if x.data_source == s][:args.n_per_source]]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    engine = VLLMPolicy(args.model, enable_lora=True)
    records = run_l0("pi0", PolicyView(engine, None), EnvFactory(args.search_url), questions, out)
    report = full_report(records)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    decision = l0_confirm_decision(report)
    (out / "decision.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps({k: decision[k] for k in ("G1_positive", "G2_positive", "outcome")}))


if __name__ == "__main__":
    main()
