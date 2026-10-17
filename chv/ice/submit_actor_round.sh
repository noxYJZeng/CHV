#!/usr/bin/env bash
# Group 1 of chv/ACTOR_PLAN.md: 4 conditions x seeds 17/29/43 in two serial lanes (at most 2 jobs run at once).
#   bash chv/ice/submit_actor_round.sh [job id that lane B waits for]
set -euo pipefail
X=(--exclude=atl1-1-03-013-3-0 -t 07:00:00 --parsable)
prevA=""; prevB=${1:-}
dep() { [ -n "$1" ] && echo "--dependency=afterany:$1" || true; }
prevB=$(sbatch "${X[@]}" $(dep "$prevB") -t 01:30:00 chv/ice/eval_pi0.sbatch); echo "pi0 eval $prevB"
for s in 17 29 43; do
  for c in grpo frozen_sft; do
    prevA=$(COND=$c SEED=$s sbatch "${X[@]}" $(dep "$prevA") -J "actor-$c-s$s" chv/ice/stage2.sbatch); echo "A $c s$s $prevA"
  done
  for c in frozen_chv seed_sync; do
    prevB=$(COND=$c SEED=$s sbatch "${X[@]}" $(dep "$prevB") -J "actor-$c-s$s" chv/ice/stage2.sbatch); echo "B $c s$s $prevB"
  done
done
