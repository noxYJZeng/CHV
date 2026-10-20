#!/usr/bin/env bash
#SBATCH -J chv-cf-l0
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out
# Step 1a-L0 confirmation of chv/CF_PLAN.md (pi_0, L0, 500 NQ + 500 HotpotQA new questions, fixed search arm).
# Runs on H100 too (sbatch --gres=gpu:h100:1 ...; chunked retriever load). Phase files make a resubmitted job resume.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.45
"$PY_CHV" -m chv.scripts.cf_l0_confirm --splits_v2 "$C/splits_v2.json" --splits_cf "$C/splits_cf.json" \
    --splits_out "$C/splits_cf_l0.json" --questions "$C/questions.jsonl" --model "$PI0" --search_url "$SEARCH_URL" \
    --out_dir "$C/eval/cf_l0_confirm"
sha256sum "$C/splits_cf_l0.json"
