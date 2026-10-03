#!/usr/bin/env bash
#SBATCH -J chv-eval
#SBATCH -t 08:00:00
#SBATCH --mem=64G
#SBATCH -c 8
# Usage: SPLIT=dev|audit sbatch $SLURM_PARTITION $SLURM_GPU chv/ice/eval_ha.sbatch
# The audit split is run once, after all settings are frozen (preregistration).
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/chv/ice/config.sh"   # submit from the repo root
cd "$CHV_ROOT"
SPLIT=${SPLIT:?set SPLIT}; B="$DATA/chv/banks"; E="$DATA/chv/eval/$SPLIT"; mkdir -p "$E"
py() { conda run --no-capture-output -n "$CONDA_SEED" python -m "$@"; }

py chv.scripts.write_skills --sources "$B/${SPLIT}_sources.jsonl" --model "$PI0" --name sft --out "$E/sft.jsonl"
skills=("$E/sft.jsonl")
for s in 17 29 43; do
  for m in chv likelihood; do
    run="$DATA/chv/runs/writer_${m}_s${s}/update_100"
    [ -d "$run" ] || continue
    py chv.scripts.write_skills --sources "$B/${SPLIT}_sources.jsonl" --model "$PI0" --lora "$run" \
        --name "${m}_s${s}" --out "$E/${m}_s${s}.jsonl"
    skills+=("$E/${m}_s${s}.jsonl")
  done
done
py chv.scripts.score_skills --bank "$B/$SPLIT.jsonl" --skills "${skills[@]}" --scorer "$PI0" --out "$E/deltas.jsonl"
py chv.scripts.analyze_ha --bank "$B/$SPLIT.jsonl" --deltas "$E/deltas.jsonl" --chv chv_s17 chv_s29 chv_s43 \
    --baseline sft --extra likelihood_s17 likelihood_s29 likelihood_s43 --out "$E/report.json"
