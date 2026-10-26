"""Step 1a of chv/CF_PLAN.md: type values, cross-fitted selection and answer-free guidance at L0 / L1 states.

  python -m chv.scripts.cf_1a --splits splits_cf.json --questions questions.jsonl --model $PI0 \
      --policy pi0 --policy grpo_s29=runs/stage2_grpo_s29/final/actor --out_dir eval/cf_1a

Phases per policy, each written to its own file and skipped when present (a resubmitted job resumes):
states -> AB (12 type-forced repetitions per type: first 6 = A half, last 6 = B half) -> guidance
assignment from A -> C (guidance executions, 8 per condition). The report and the preregistered decision
are written last.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from chv.search_episode import Episode, EnvFactory, Question, new_episode, prefix, run_episodes
from chv.type_value import TYPES, assign_guidance, full_report, measure_guidance, measure_types, primary_decision

N_PER_SOURCE = 150
SMOKE_PER_SOURCE = 5  # the first 5 per source were the smoke test; they never enter the formal run
REPS_PER_HALF = 6
N_GUIDANCE = 8
L1_TRIES = 4
TEMPERATURE = 1.0


class PolicyView:
    """One vLLM engine; ``lora_path`` None = pi_0."""

    def __init__(self, engine, lora_path: Optional[str]):
        self.engine, self.lora = engine, lora_path

    def generate(self, prompts, n=1, temperature=1.0, seed=None, seeds=None, **kw):
        return self.engine.generate(prompts, n=n, temperature=temperature, seed=seed, lora_path=self.lora, seeds=seeds)

    def generate_partial(self, prompts, partials, stops, temperature=1.0, seed=None):
        return self.engine.generate_partial(prompts, partials, stops, temperature=temperature, seed=seed,
                                            lora_path=self.lora)


def sample_states(questions: List[Question], policy, env_factory, name: str, seed: int):
    """L0 = episode start; L1 = after the first retrieval of a natural rollout whose first action is a search
    (up to L1_TRIES rollouts). Questions without an L1 state are recorded, not replaced."""
    recs = [{"state_id": f"{name}|{q.qid}|L0", "qid": q.qid, "data_source": q.data_source, "policy": name,
             "layer": 0, "state": new_episode(q).to_dict()} for q in questions]
    found: Dict[int, Episode] = {}
    pending = list(range(len(questions)))
    for attempt in range(L1_TRIES):
        eps = run_episodes([new_episode(questions[i]) for i in pending], policy, env_factory,
                           temperature=TEMPERATURE, seed=seed + 1_000 * attempt)
        still = []
        for i, ep in zip(pending, eps):
            if len(ep.turns) > 1 and ep.turns[0].action.startswith("<search>"):
                found[i] = prefix(ep, 1)
            else:
                still.append(i)
        pending = still
        if not pending:
            break
    for i in sorted(found):
        q = questions[i]
        recs.append({"state_id": f"{name}|{q.qid}|L1", "qid": q.qid, "data_source": q.data_source, "policy": name,
                     "layer": 1, "state": found[i].to_dict()})
    unavailable = [{"qid": questions[i].qid, "data_source": questions[i].data_source, "layer": 1, "tries": L1_TRIES}
                   for i in pending]
    return recs, unavailable


def _read(p: Path) -> List[Dict]:
    return [json.loads(l) for l in p.read_text().splitlines()]


def _write(p: Path, rows: List[Dict]) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(p)


def run_policy(name: str, policy, env_factory, questions: List[Question], out: Path, seed: int) -> List[Dict]:
    f_states, f_ab, f_c = out / f"states_{name}.jsonl", out / f"ab_{name}.jsonl", out / f"c_{name}.jsonl"
    if not f_states.exists():
        recs, unavailable = sample_states(questions, policy, env_factory, name, seed)
        (out / f"unavailable_{name}.json").write_text(json.dumps(unavailable))
        _write(f_states, recs)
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
        jobs = [(i, "none") for i in range(len(recs))]
        jobs += [(i, g) for i, r in enumerate(recs) if r["decisive"] for g in ("correct", "shuffled")]
        guidance = [None if g == "none" else recs[i][g] for i, g in jobs]
        res = measure_guidance([states[i] for i, _ in jobs], guidance, policy, env_factory, N_GUIDANCE, TEMPERATURE,
                               seed + 20_000)
        for r in recs:
            r["C"] = {}
        for (i, g), x in zip(jobs, res):
            recs[i]["C"][g] = x
        _write(f_c, recs)
    return _read(f_c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help="splits_cf.json")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--model", required=True, help="pi_0")
    ap.add_argument("--policy", action="append", required=True, help="name or name=actor_lora_path")
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_per_source", type=int, default=N_PER_SOURCE)
    args = ap.parse_args()

    from chv.policy_vllm import VLLMPolicy
    from chv.scripts.build_bank import load_pool

    _, dev, _ = load_pool(args.splits, args.questions, "cf_actor_dev")
    k = SMOKE_PER_SOURCE
    questions = [q for s in ("nq", "hotpotqa") for q in [x for x in dev if x.data_source == s][k:k + args.n_per_source]]
    out = Path(args.out_dir)
    smoke = out.parent / "cf_1a_smoke"
    if smoke.resolve() != out.resolve():
        used = {json.loads(l)["qid"] for f in smoke.glob("states_*.jsonl") for l in f.read_text().splitlines()}
        assert not used & {q.qid for q in questions}, "smoke-test questions in the formal run"
    out.mkdir(parents=True, exist_ok=True)
    engine = VLLMPolicy(args.model, enable_lora=True)
    env = EnvFactory(args.search_url)
    records = []
    for k, spec in enumerate(args.policy):
        name, _, lora = spec.partition("=")
        records += run_policy(name, PolicyView(engine, lora or None), env, questions, out, seed=100_000 * (k + 1))
    report = full_report(records)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    decision = primary_decision(report)
    (out / "decision.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision))


if __name__ == "__main__":
    main()
