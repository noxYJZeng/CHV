#!/usr/bin/env bash
#SBATCH -J chv-writer
#SBATCH -t 24:00:00
#SBATCH --mem=64G
#SBATCH -c 8
# Usage: MODE=chv SEED=17 sbatch $SLURM_PARTITION $SLURM_GPU chv/ice/train_writer.sbatch
#   MODE: chv | likelihood (3 seeds each); same_question | trajectory (1 seed, UPDATES=50)
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/chv/ice/config.sh"   # submit from the repo root
cd "$CHV_ROOT"
MODE=${MODE:-chv}; SEED=${SEED:-17}; UPDATES=${UPDATES:-100}
conda run --no-capture-output -n "$CONDA_SEED" python -m chv.scripts.train_writer --model "$PI0" \
    --bank "$DATA/chv/banks/train.jsonl" --episodes "$DATA/chv/banks/train_episodes.jsonl" \
    --reward_mode "$MODE" --seed "$SEED" --updates "$UPDATES" --out "$DATA/chv/runs/writer_${MODE}_s${SEED}"
