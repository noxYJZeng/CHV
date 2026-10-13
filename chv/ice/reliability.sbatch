#!/usr/bin/env bash
#SBATCH -J chv-reliability
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# Diagnostic: target-state count (4/16/32) vs continuation-label reliability for skill rankings.
# 8 candidates (T=1) for each of 32 hotpotqa dev sources, from the 1.7B SFT writer and the 8B writer,
# scored on the cached (hotpotqa-only) K=4, R=16 train bank; no writer evaluated here was trained on it.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; R="$DATA/chv/eval/diag_reliability"; mkdir -p "$R"
BANK="$B/train_hotpotqa_only.jsonl"
for w in sft strong; do
  m="$PI0"; [ "$w" = strong ] && m="$ANNOTATOR_MODEL"
  "$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --data_source hotpotqa --limit 32 --model "$m" \
      --name "$w" --n 8 --temperature 1.0 --seed 2 --out "$R/cands_$w.jsonl"
  "$PY_CHV" -m chv.scripts.reliability --bank "$BANK" --skills "$R/cands_$w.jsonl" --scorer "$PI0" --returns "$RETURNS" \
      --out_dir "$R/$w"
done
