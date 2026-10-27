#!/bin/bash -l
#SBATCH -J chv-train-manifest
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o slurm-%x-%j.out
# CPU only: training parquet for the SEED-schedule GRPO baseline without the sealed v2_confirm pool
# (chv/scripts/make_train_manifest.py). Refuses to overwrite an existing manifest.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
OUT="$DATA/chv/train_manifests/minus_v2_confirm"
[ -e "$OUT/manifest.json" ] && { echo "REFUSED: $OUT/manifest.json exists"; exit 1; }
"$PY_CHV" -m chv.scripts.make_train_manifest --train_parquet "$DATA/searchR1/train.parquet" \
    --splits "$DATA/chv/splits_v2.json" --exclude v2_confirm --questions "$DATA/chv/questions.jsonl" \
    --expect_excluded 1200 --expect_output 168415 --out "$OUT"
