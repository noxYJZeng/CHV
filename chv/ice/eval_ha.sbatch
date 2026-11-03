#!/usr/bin/env bash
#SBATCH -J chv-eval-ha
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%x-%j.out
# SPLIT=dev (tuning, Oct 29 gate) | audit (once, after settings are frozen)
# REQUIRE_ALL=1: fail when any of the six writer runs is missing (chv/scale/), instead of skipping it.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"
SPLIT=${SPLIT:?set SPLIT}; B="$DATA/chv/banks"; E="$DATA/chv/eval/$SPLIT"; mkdir -p "$E"
"$PY_CHV" -m chv.scripts.write_skills --sources "$B/${SPLIT}_sources.jsonl" --model "$PI0" --name sft --out "$E/sft.jsonl"
skills=("$E/sft.jsonl")
for s in 17 29 43; do
  for m in chv likelihood; do
    run="$DATA/chv/runs/writer_${m}_s${s}/update_100"
    if [ ! -d "$run" ]; then [ "${REQUIRE_ALL:-0}" = 1 ] && { echo "missing $run"; exit 1; }; continue; fi
    "$PY_CHV" -m chv.scripts.write_skills --sources "$B/${SPLIT}_sources.jsonl" --model "$PI0" --lora "$run" \
        --name "${m}_s${s}" --out "$E/${m}_s${s}.jsonl"
    skills+=("$E/${m}_s${s}.jsonl")
  done
done
"$PY_CHV" -m chv.scripts.score_skills --bank "$B/$SPLIT.jsonl" --skills "${skills[@]}" --scorer "$PI0" --out "$E/deltas.jsonl"
"$PY_CHV" -m chv.scripts.analyze_ha --bank "$B/$SPLIT.jsonl" --deltas "$E/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 \
    --baseline sft --extra likelihood_s17 likelihood_s29 likelihood_s43 --returns "$RETURNS" --out "$E/report_$RETURNS.json"
