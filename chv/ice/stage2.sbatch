#!/usr/bin/env bash
#SBATCH -J chv-stage2
#SBATCH -t 48:00:00
#SBATCH --mem=96G
#SBATCH -c 8
# Usage: COND=seed_sync|frozen_sft|frozen_chv|branch_adv|grpo SEED=17 sbatch $SLURM_PARTITION $SLURM_GPU chv/ice/stage2.sbatch
# Runs only after the Oct 29 gate passes. ENV_STEP_CAP is shared by all conditions (set it from the
# env steps of a plain 100-update run, measured in the pilot).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/chv/ice/config.sh"   # submit from the repo root
cd "$CHV_ROOT"
COND=${COND:?set COND}; SEED=${SEED:-17}; CAP=${ENV_STEP_CAP:-0}
WRITER=${WRITER_LORA:-$DATA/chv/runs/writer_chv_s${SEED}/update_100}
conda run --no-capture-output -n "$CONDA_SEED" python -m chv.scripts.train_stage2 --condition "$COND" --seed "$SEED" \
    --model "$PI0" --writer_lora "$WRITER" --splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" \
    --search_url "$SEARCH_URL" --env_step_cap "$CAP" --out "$DATA/chv/runs/stage2_${COND}_s${SEED}"
conda run --no-capture-output -n "$CONDA_SEED" python -m chv.scripts.eval_policy --panels "$DATA/chv/test_panels.json" \
    --model "$PI0" --lora "$DATA/chv/runs/stage2_${COND}_s${SEED}/final/actor" --search_url "$SEARCH_URL" \
    --out "$DATA/chv/eval/stage2_${COND}_s${SEED}.json"
