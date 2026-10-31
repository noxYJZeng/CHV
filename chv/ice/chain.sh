#!/usr/bin/env bash
# Submit the same job N times, each starting after the previous one ends (any state).
# Trainers resume from <out>/ckpt, so long runs continue across the 16 h GPU limit.
#   MODE=chv SEED=17 bash chv/ice/chain.sh 3 chv/ice/train_writer.sbatch   (environment variables are passed through)
set -euo pipefail
n=$1; job=$2; shift 2
prev=$(sbatch --parsable "$@" "$job")
echo "$prev"
for _ in $(seq 2 "$n"); do
  prev=$(sbatch --parsable --dependency=afterany:"$prev" "$@" "$job")
  echo "$prev"
done
