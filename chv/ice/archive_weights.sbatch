#!/usr/bin/env bash
#SBATCH -J chv-archive-weights
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out
# Stage the Stage-1 weights (pi_0 and the evaluated writer adapters) as GitHub release assets in $STAGE, checked
# against the sha256 recorded by the evaluation jobs (chv/scripts/archive_weights.py). Upload them from a machine
# where `gh` is logged in: python -m chv.scripts.archive_weights upload --stage <copy of $STAGE>.
# ACTION=fetch restores the weights from the release into $DATA (needs `gh`).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
STAGE=${STAGE:-$DATA/release_stage1_weights}
if [ "${ACTION:-pack}" = pack ]; then
  "$PY_CHV" -m chv.scripts.archive_weights pack --data "$DATA" --stage "$STAGE"
else
  "$PY_CHV" -m chv.scripts.archive_weights "$ACTION" --data "$DATA"
fi
