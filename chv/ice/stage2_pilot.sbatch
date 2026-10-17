#!/usr/bin/env bash
#SBATCH -J chv-stage2-pilot
#SBATCH -p ice-gpu
#SBATCH -c 8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%x-%j.out
# Throughput pilot for the Actor experiment (chv/ACTOR_PLAN.md): each condition runs PILOT_UPDATES real-size
# updates (64 questions x 8 episodes), seed 17, into runs/pilot_stage2_*; then one greedy evaluation of pi_0
# on EVAL_LIMIT questions per test set. Only seconds, env steps and tokens are used; no result is analysed.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.3
N=${PILOT_UPDATES:-3}; LIMIT=${EVAL_LIMIT:-100}
for COND in grpo frozen_sft frozen_chv seed_sync; do
  OUT="$DATA/chv/runs/pilot_stage2_${COND}_s17"
  [ -f "$OUT/DONE" ] && continue
  t0=$(date +%s)
  "$PY_CHV" -m chv.scripts.train_stage2 --condition "$COND" --seed 17 --updates "$N" --model "$PI0" \
      --writer_lora "$DATA/chv/runs/writer_chv_s17/update_100" --splits "$DATA/chv/splits_v2.json" \
      --questions "$DATA/chv/questions.jsonl" --search_url "$SEARCH_URL" --out "$OUT"
  echo "pilot $COND: $(( $(date +%s) - t0 )) s for $N updates (incl. model load)"
done
t0=$(date +%s)
"$PY_CHV" -m chv.scripts.eval_policy --panels "$DATA/chv/test_panels.json" --model "$PI0" \
    --limit_per_source "$LIMIT" --search_url "$SEARCH_URL" --out "$DATA/chv/eval/pilot_stage2_pi0_eval.json"
echo "pilot eval: $(( $(date +%s) - t0 )) s for $LIMIT questions per test set"
