#!/usr/bin/env bash
#SBATCH -J chv-banks
#SBATCH -t 12:00:00
#SBATCH --mem=64G
#SBATCH -c 8
# Usage: STAGE=smoke|pilot|banks sbatch $SLURM_PARTITION $SLURM_GPU chv/ice/banks.sbatch
#   smoke : 4 questions, checks the full path end to end
#   pilot : 64 pilot states, K=8, 32 continuations -> choose R
#   banks : train (K=4), dev and audit (K=8) banks with R from the pilot
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/chv/ice/config.sh"   # submit from the repo root
cd "$CHV_ROOT"
B="$DATA/chv/banks"
common=(--splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" --model "$PI0" --search_url "$SEARCH_URL")
run() { conda run --no-capture-output -n "$CONDA_SEED" python -m chv.scripts.build_bank "${common[@]}" "$@"; }

case "${STAGE:?set STAGE}" in
  smoke)
    run --pool pilot --limit 4 --K 2 --R 2 --out "$B/smoke.jsonl" ;;
  pilot)
    run --pool pilot --K 8 --R 32 --out "$B/pilot.jsonl"
    conda run -n "$CONDA_SEED" python -m chv.scripts.r_pilot --bank "$B/pilot.jsonl" --out "$B/r_choice.json" ;;
  banks)
    R=$(python3 -c "import json;print(json.load(open('$B/r_choice.json'))['R'])")
    run --pool train --limit 640 --K 4 --R "$R" --out "$B/train.jsonl" --episodes_out "$B/train_episodes.jsonl"
    run --pool dev_target --K 8 --R "$R" --out "$B/dev.jsonl" --sources_out "$B/dev_sources.jsonl"
    run --pool audit_target --K 8 --R "$R" --outcome_R "$R" --out "$B/audit.jsonl" --sources_out "$B/audit_sources.jsonl" ;;
esac
