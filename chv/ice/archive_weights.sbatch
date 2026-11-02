#!/usr/bin/env bash
#SBATCH -J chv-archive-weights
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Upload pi_0 and the evaluated writer adapters to private Hugging Face repositories and verify them against the
# local files and the sha256 recorded by the evaluation jobs (chv/scripts/archive_weights.py).
# ACTION=fetch downloads them into $DATA instead (for a fresh checkout), ACTION=verify only checks.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
"$PY_CHV" -m chv.scripts.archive_weights "${ACTION:-upload}" --data "$DATA"
