"""Same-question sources: one fresh pi_0 episode on each bank state's own question (diagnostic).

The output has the format of ``build_bank --sources_out`` with the target's own question as the
source, so ``write_skills`` turns it into same-question skills. The episode is a new sample, so it
carries no information about the bank's siblings or their returns.

  python -m chv.scripts.sample_target_episodes --bank banks/dev.jsonl --model $PI0 \
      --search_url $SEARCH_URL --out eval/dev/diag/dev_sameq_sources.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--model", required=True, help="pi_0")
    ap.add_argument("--search_url", required=True)
    ap.add_argument("--seed", type=int, default=777, help="distinct from the bank seeds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from chv.fork import Fork
    from chv.policy_vllm import VLLMPolicy
    from chv.search_episode import EnvFactory, Question, new_episode, run_episodes

    forks = [Fork.from_dict(json.loads(l)) for l in Path(args.bank).read_text().splitlines()]
    qs = [Question(**f.state["q"]) for f in forks]
    eps = run_episodes([new_episode(q) for q in qs], VLLMPolicy(args.model), EnvFactory(args.search_url),
                       temperature=1.0, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for fk, ep in zip(forks, eps):
            f.write(json.dumps({"target_fork_id": fk.fork_id, "source": ep.to_dict()}) + "\n")
    print({"episodes": len(eps), "success": sum((e.reward or 0) >= 1 for e in eps) / len(eps)})


if __name__ == "__main__":
    main()
