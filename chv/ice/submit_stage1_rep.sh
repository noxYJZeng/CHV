#!/usr/bin/env bash
# Stage-1 corrected-bank replication (chv/STAGE1_REPLICATION.md): six writers on banks/train.jsonl, two at a time,
# then the evaluation once all six succeeded. Run from the repository root on ICE.
set -euo pipefail
X=(--exclude=atl1-1-03-013-3-0,atl1-1-03-017-16-0,atl1-1-03-018-2-0)
sub() { sbatch --parsable "${X[@]}" "$@"; }
dep=(); ids=()
for pair in "chv 17 chv 29" "chv 43 likelihood 17" "likelihood 29 likelihood 43"; do
  set -- $pair
  a=$(MODE=$1 SEED=$2 TAG=_fixbank sub "${dep[@]}" -J "chv-writer-$1-$2-fix" --export=ALL chv/ice/train_writer.sbatch)
  b=$(MODE=$3 SEED=$4 TAG=_fixbank sub "${dep[@]}" -J "chv-writer-$3-$4-fix" --export=ALL chv/ice/train_writer.sbatch)
  echo "$1 s$2: $a   $3 s$4: $b"; ids+=("$a" "$b"); dep=(--dependency=afterany:$a:$b)
done
e=$(sub --dependency=afterok:$(IFS=:; echo "${ids[*]}") chv/ice/stage1_rep_eval.sbatch)
echo "eval: $e"
