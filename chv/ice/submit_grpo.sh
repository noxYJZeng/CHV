#!/usr/bin/env bash
# Submit one SEED-schedule GRPO run as a chain of 4-GPU links plus the final merge + full-test evaluation.
#   bash chv/ice/submit_grpo.sh <run name> <init model dir> [links, default 4]
# Each link is queued twice (4x H100 and 4x H200, one job name per link; the first to start cancels its twin,
# chv/ice/lib.sh race_twins). Link i+1 starts after both copies of link i ended (afterany); a link exits at once
# when the run is finished and stops the chain after a failed job (chv/ice/grpo_seed.sbatch).
# Refuses a run directory that already exists unless RESUME=1.
set -euo pipefail
source chv/ice/config.sh
run=$1; init=$2; links=${3:-4}
rd="$DATA/chv/runs/grpo_seed/$run"
if [ -e "$rd" ] && [ "${RESUME:-0}" != 1 ]; then echo "REFUSED: $rd exists (RESUME=1 to continue it)"; exit 1; fi
[ -s "$init/config.json" ] || { echo "no model at $init"; exit 1; }
man="${TRAIN_DIR:-$DATA/chv/train_manifests/minus_v2_confirm}/manifest.json"
[ -s "$man" ] || { echo "no training manifest at $man (sbatch chv/ice/train_manifest.sbatch)"; exit 1; }
X=(--exclude=atl1-1-03-013-3-0,atl1-1-03-017-16-0,atl1-1-03-018-2-0 --parsable --export=ALL,RUN="$run",INIT="$init")
dep=()
for i in $(seq 1 "$links"); do
  name="chv-grpo-${run//\//-}-L$i"
  a=$(sbatch "${X[@]}" "${dep[@]}" -J "$name" --gres=gpu:h100:4 chv/ice/grpo_seed.sbatch)
  b=$(sbatch "${X[@]}" "${dep[@]}" -J "$name" --gres=gpu:h200:4 chv/ice/grpo_seed.sbatch)
  echo "link $i: h100 $a h200 $b"
  dep=(--dependency=afterany:$a:$b)
done
name="chv-grpo-${run//\//-}-final"
a=$(sbatch "${X[@]}" "${dep[@]}" -J "$name" --gres=gpu:h100:1 chv/ice/grpo_final.sbatch)
b=$(sbatch "${X[@]}" "${dep[@]}" -J "$name" --gres=gpu:h200:1 chv/ice/grpo_final.sbatch)
echo "final: h100 $a h200 $b"
