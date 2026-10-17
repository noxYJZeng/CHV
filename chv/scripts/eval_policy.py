"""Greedy EM and token F1 of a Stage-2 policy (pi_0 + actor LoRA) on the fixed test panels.

  python -m chv.scripts.eval_policy --make_panels --test_parquet $DATA/searchR1/test.parquet --panels panels.json
  python -m chv.scripts.eval_policy --panels panels.json --model $PI0 --lora runs/stage2_x/final/actor --out x.json
  python -m chv.scripts.eval_policy --compare a.json b.json [--metric f1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chv.stage2.evaluation import macro_em, make_test_panels, paired_bootstrap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make_panels", action="store_true")
    ap.add_argument("--test_parquet")
    ap.add_argument("--panels")
    ap.add_argument("--model")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--search_url", default="http://127.0.0.1:8000/retrieve")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--metric", choices=("em", "f1"), default="em", help="--compare only")
    ap.add_argument("--limit_per_source", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    if args.make_panels:
        Path(args.panels).write_text(json.dumps(make_test_panels(args.test_parquet)))
        return
    if args.compare:
        key = "per_question" if args.metric == "em" else "per_question_f1"
        a, b = (json.loads(Path(p).read_text())[key] for p in args.compare)
        print(json.dumps(paired_bootstrap(a, b), indent=1))
        return

    from chv.fork import final_answer
    from chv.policy_vllm import VLLMPolicy
    from chv.returns import f1_score
    from chv.search_episode import EnvFactory, Question, new_episode, run_episodes

    panels = json.loads(Path(args.panels).read_text())
    qs = [Question(**q) for rows in panels.values() for q in rows[:args.limit_per_source]]
    policy = VLLMPolicy(args.model, enable_lora=args.lora is not None)

    class View:
        def generate(self, prompts, n=1, temperature=0.0, seed=None):
            return policy.generate(prompts, n=n, temperature=0.0, seed=seed, lora_path=args.lora)

    eps = run_episodes([new_episode(q) for q in qs], View(), EnvFactory(args.search_url), temperature=0.0, seed=0)
    per_q, per_f1, turns = {}, {}, []
    for ep in eps:
        gt = ep.q.ground_truth
        golds = list(gt["target"] if isinstance(gt, dict) else gt)
        per_q.setdefault(ep.q.data_source, {})[ep.q.qid] = float(ep.reward or 0.0)
        per_f1.setdefault(ep.q.data_source, {})[ep.q.qid] = f1_score(final_answer(ep), golds)
        turns.append(len(ep.turns))
    report = {"macro_em": macro_em(per_q), "macro_f1": macro_em(per_f1),
              "em": {s: 100.0 * sum(v.values()) / len(v) for s, v in per_q.items()},
              "f1": {s: 100.0 * sum(v.values()) / len(v) for s, v in per_f1.items()},
              "mean_turns": sum(turns) / len(turns), "per_question": per_q, "per_question_f1": per_f1}
    Path(args.out).write_text(json.dumps(report))
    print(json.dumps({k: report[k] for k in ("macro_em", "macro_f1", "em", "f1", "mean_turns")}, indent=1))


if __name__ == "__main__":
    main()
