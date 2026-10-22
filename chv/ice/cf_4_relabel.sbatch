#!/usr/bin/env bash
#SBATCH -J chv-cf-4a-relabel
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 4, step 4a of chv/CF_PLAN.md: type values of pi_0 and the three 1b grpo Actors on the
# answer-labelled L0 states. Each policy's file is skipped when it exists (a resubmitted job resumes).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"
start_retriever 0
CHV_VLLM_GPU_UTIL=0.45 "$PY_CHV" -m chv.scripts.cf_4 relabel --splits "$C/splits_cf_1b.json" --questions "$C/questions.jsonl" \
    --model "$PI0" --labels "$C/eval/cf_1b/labels_1b.json" --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" \
    --runs "$C/runs" --search_url "$SEARCH_URL" --out "$C/eval/cf_4"
