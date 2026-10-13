#!/usr/bin/env bash
# Submit the Stage-1 chain with dependencies (run from the repo root on the login node):
#   smoke -> warm-start data -> SFT (pi_0) -> R pilot -> banks -> 8 writer runs (2 links each) -> dev HA report
# afterok: a failed step stops everything after it. Job ids are appended to $DATA/logs/pipeline_jobs.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/config.sh
mkdir -p "$DATA/logs"
log="$DATA/logs/pipeline_jobs.txt"; echo "== $(date)" >> "$log"
sub() {  # log first (never through a pipe), then report; a closed stdout/stderr must not abort the submission
  local name=$1; shift; local id; id=$(sbatch --parsable "$@"); echo "$name $id" >> "$log"
  { echo "$name $id" >&2; } 2>/dev/null || true; echo "$id"; }

# START_AT=smoke|warmstart|sft|pilot|banks|writers skips the earlier steps (their outputs must already exist).
START_AT=${START_AT:-$([ "${SKIP_SMOKE:-0}" = 1 ] && echo warmstart || echo smoke)}
order=(smoke warmstart sft pilot banks writers); start=0
for i in "${!order[@]}"; do [ "${order[$i]}" = "$START_AT" ] && start=$i; done
dep=""
after() { [ -n "$1" ] && echo "--dependency=afterok:$1" || true; }
[ $start -le 0 ] && dep=$(sub smoke chv/ice/smoke.sbatch)
[ $start -le 1 ] && dep=$(sub warmstart_data $(after "$dep") chv/ice/warmstart_data.sbatch)
[ $start -le 2 ] && dep=$(sub sft $(after "$dep") chv/ice/sft.sbatch)
[ $start -le 3 ] && dep=$(STAGE=pilot sub pilot $(after "$dep") -t 06:00:00 chv/ice/banks.sbatch)
[ $start -le 4 ] && dep=$(STAGE=banks sub banks $(after "$dep") chv/ice/banks.sbatch)
BANKS=$dep
finals=()
for m in chv likelihood; do
  for s in 17 29 43; do
    a=$(MODE=$m SEED=$s sub "writer_${m}_s${s}_1" $(after "$BANKS") chv/ice/train_writer.sbatch)
    b=$(MODE=$m SEED=$s sub "writer_${m}_s${s}_2" --dependency=afterany:"$a" chv/ice/train_writer.sbatch)
    finals+=("$b")
  done
done
for m in same_question trajectory; do
  MODE=$m SEED=17 UPDATES=50 sub "writer_${m}_s17" $(after "$BANKS") chv/ice/train_writer.sbatch >/dev/null
done
SPLIT=dev sub eval_dev --dependency=afterok:$(IFS=:; echo "${finals[*]}") chv/ice/eval_ha.sbatch >/dev/null
echo "submitted; see $log" >&2
