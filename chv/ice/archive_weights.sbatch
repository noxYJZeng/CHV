#!/usr/bin/env bash
#SBATCH -J chv-archive-weights
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Stage the Stage-1 weights (pi_0 and the evaluated writer adapters) as GitHub release assets in $STAGE, checked
# against the sha256 recorded by the evaluation jobs (chv/scripts/archive_weights.py). ACTION=upload uploads them to
# the release (needs `gh auth login` once), ACTION=verify checks the release against the staged files.
# ACTION=fetch restores the weights from the release into $DATA (needs `gh`).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
STAGE=${STAGE:-$DATA/release_stage1_weights}
export PATH="$HOME/scratch/bin:$PATH" GH_REPO=${GH_REPO:-noxYJZeng/CHV}   # gh, logged in with `gh auth login`
case ${ACTION:-pack} in
  pack) "$PY_CHV" -m chv.scripts.archive_weights pack --data "$DATA" --stage "$STAGE" ;;
  upload|verify) "$PY_CHV" -m chv.scripts.archive_weights "$ACTION" --stage "$STAGE" ;;
  *)
  "$PY_CHV" -m chv.scripts.archive_weights "$ACTION" --data "$DATA" ;;
esac
