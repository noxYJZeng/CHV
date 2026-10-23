#!/usr/bin/env bash
#SBATCH -J chv-cf-4c-final
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=128G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out
# Amendment 4, step 4c: decision-token probabilities for pi_0, the 1b grpo Actors and the 4c Actors, then the
# frozen analysis. The 1b grpo and pi_0 evaluations are linked in as the reference (same data, settings, eval).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
C="$DATA/chv"; E="$C/eval/cf_4c"; mkdir -p "$E"
for S in 17 29 43; do ln -sf "$C/eval/cf_1b/grpo_s$S.json" "$E/grpo_s$S.json"; done
ln -sf "$C/eval/cf_1b/pi0.json" "$E/pi0.json"
CHV_VLLM_GPU_UTIL=0.6 "$PY_CHV" -m chv.scripts.cf_4 probs --heldout "$C/eval/cf_l0_confirm/c_pi0.jsonl" --model "$PI0" \
    --runs "$C/runs" --out "$E"
"$PY_CHV" -m chv.scripts.cf_4 analyze4c --runs "$C/runs" --out "$E"
