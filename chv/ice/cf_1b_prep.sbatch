#!/usr/bin/env bash
#SBATCH -J chv-cf-1b-prep
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=192G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Step 1b of chv/CF_PLAN.md, preparation: cf_1b_train pool + pi_0 L0 labels, pi_0 reference evaluation,
# lambda* calibration. Each part is skipped when its output exists (a resubmitted job resumes).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
C="$DATA/chv"; E="$C/eval/cf_1b"; mkdir -p "$E"
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.45
"$PY_CHV" -m chv.scripts.cf_1b labels --splits_v2 "$C/splits_v2.json" --splits_l0 "$C/splits_cf_l0.json" \
    --splits_out "$C/splits_cf_1b.json" --questions "$C/questions.jsonl" --model "$PI0" --search_url "$SEARCH_URL" --out "$E"
sha256sum "$C/splits_cf_1b.json" "$E/labels_1b.json"
[ -f "$E/pi0.json" ] || "$PY_CHV" -m chv.scripts.cf_1b evaluate --splits "$C/splits_cf_1b.json" --questions "$C/questions.jsonl" \
    --model "$PI0" --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --search_url "$SEARCH_URL" --out "$E/pi0.json"
export CHV_VLLM_GPU_UTIL=0.3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY_CHV" -m chv.scripts.cf_1b calibrate --splits "$C/splits_cf_1b.json" --questions "$C/questions.jsonl" --model "$PI0" \
    --search_url "$SEARCH_URL" --out "$E"
cat "$E/lambda.json"
