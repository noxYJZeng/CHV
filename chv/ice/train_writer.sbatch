#!/usr/bin/env bash
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
#SBATCH -J chv-writer
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
# MODE=chv|likelihood (seeds 17/29/43) or same_question|trajectory (UPDATES=50). Resumes from <out>/ckpt.
# TAG=<suffix> writes runs/writer_<mode>_s<seed><suffix> (Stage-1 corrected-bank replication: TAG=_fixbank,
# chv/STAGE1_REPLICATION.md); the bank and episode hashes are recorded in <out>/inputs.sha256.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
export CHV_VLLM_GPU_UTIL=0.35   # vLLM samples skills; the HF writer and frozen scorer share the GPU
MODE=${MODE:-chv}; SEED=${SEED:-17}; UPDATES=${UPDATES:-100}; TAG=${TAG:-}
OUT="$DATA/chv/runs/writer_${MODE}_s${SEED}${TAG}"; mkdir -p "$OUT"
sha256sum "$DATA/chv/banks/train.jsonl" "$DATA/chv/banks/train_episodes.jsonl" "$PI0"/*.safetensors > "$OUT/inputs.sha256.job$SLURM_JOB_ID"
if [ -f "$OUT/inputs.sha256" ]; then cmp -s "$OUT/inputs.sha256" "$OUT/inputs.sha256.job$SLURM_JOB_ID" || { echo "inputs changed since the first job of $OUT"; exit 1; }
  rm "$OUT/inputs.sha256.job$SLURM_JOB_ID"
else mv "$OUT/inputs.sha256.job$SLURM_JOB_ID" "$OUT/inputs.sha256"; fi
"$PY_CHV" -m chv.scripts.train_writer --model "$PI0" --bank "$DATA/chv/banks/train.jsonl" \
    --episodes "$DATA/chv/banks/train_episodes.jsonl" --reward_mode "$MODE" --returns "$RETURNS" --seed "$SEED" --updates "$UPDATES" \
    --out "$OUT"
