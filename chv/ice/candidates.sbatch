#!/usr/bin/env bash
#SBATCH -J chv-candidates
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%x-%j.out
# Diagnostic (dev only): 16 sampled candidates per dev source from the SFT and CHV writers, scored on
# disjoint selection/validation sets of cross-question states (chv.scripts.candidate_search).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
B="$DATA/chv/banks"; D="$DATA/chv/eval/dev/diag"; mkdir -p "$D"
N=${N:-16}
"$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$PI0" --name sft --n "$N" \
    --temperature 1.0 --seed 1 --out "$D/cands_sft.jsonl"
"$PY_CHV" -m chv.scripts.write_skills --sources "$B/dev_sources.jsonl" --model "$PI0" --name chv_s17 --n "$N" \
    --temperature 1.0 --seed 1 --lora "$DATA/chv/runs/writer_chv_s17/update_100" --out "$D/cands_chv_s17.jsonl"
for w in sft chv_s17; do
  "$PY_CHV" -m chv.scripts.candidate_search --bank "$B/dev.jsonl" --skills "$D/cands_$w.jsonl" --scorer "$PI0" \
      --returns "$RETURNS" --out_dir "$D/cands_$w"
done
