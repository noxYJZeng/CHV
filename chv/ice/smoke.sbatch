#!/usr/bin/env bash
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH -o slurm-%x-%j.out
#SBATCH -J chv-smoke
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=200G
#SBATCH -t 04:00:00
# GPU smoke test at tiny scale with the base model standing in for pi_0. Exercises the in-job retriever, vLLM
# sampling with per-request seeds and LoRA, bank building, one writer update, skill writing and scoring, one
# Stage-2 update (seed_sync, branch_adv) and policy evaluation. Outputs go to $DATA/smoke.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
start_retriever 0
export CHV_VLLM_GPU_UTIL=0.3
S="$DATA/smoke"; rm -rf "$S"; mkdir -p "$S"
bank() { "$PY_CHV" -m chv.scripts.build_bank --splits "$DATA/chv/splits.json" --questions "$DATA/chv/questions.jsonl" \
           --model "$BASE_MODEL" --search_url "$SEARCH_URL" "$@"; }
echo "== bank"; bank --pool pilot --limit 16 --K 2 --R 2 --out "$S/bank.jsonl" --episodes_out "$S/episodes.jsonl"
bank --pool dev_target --limit 8 --K 4 --R 2 --out "$S/dev.jsonl" --sources_out "$S/dev_sources.jsonl"
echo "== writer"; "$PY_CHV" -m chv.scripts.train_writer --model "$BASE_MODEL" --bank "$S/bank.jsonl" \
    --episodes "$S/episodes.jsonl" --updates 1 --sources_per_update 4 --targets_per_update 4 --targets_per_skill 2 \
    --M 2 --out "$S/writer"
echo "== skills"; "$PY_CHV" -m chv.scripts.write_skills --sources "$S/dev_sources.jsonl" --model "$BASE_MODEL" --name sft --out "$S/sft.jsonl"
"$PY_CHV" -m chv.scripts.write_skills --sources "$S/dev_sources.jsonl" --model "$BASE_MODEL" --lora "$S/writer/update_1" \
    --name w1 --out "$S/w1.jsonl"
"$PY_CHV" -m chv.scripts.score_skills --bank "$S/dev.jsonl" --skills "$S/sft.jsonl" "$S/w1.jsonl" --scorer "$BASE_MODEL" --out "$S/deltas.jsonl"
"$PY_CHV" -m chv.scripts.analyze_ha --bank "$S/dev.jsonl" --deltas "$S/deltas.jsonl" --chv w1 --baseline sft --B 200 || true
for c in seed_sync branch_adv; do
  echo "== stage2 $c"; "$PY_CHV" -m chv.scripts.train_stage2 --condition "$c" --model "$BASE_MODEL" --splits "$DATA/chv/splits.json" \
      --questions "$DATA/chv/questions.jsonl" --search_url "$SEARCH_URL" --updates 1 --questions_per_update 2 --group_size 2 \
      --forks_per_update 2 --branch_K 2 --out "$S/stage2_$c"
done
echo "== eval"; "$PY_CHV" -m chv.scripts.eval_policy --panels "$DATA/chv/test_panels.json" --model "$BASE_MODEL" \
    --lora "$S/stage2_seed_sync/final/actor" --search_url "$SEARCH_URL" --limit_per_source 3 --out "$S/eval.json"
echo SMOKE_OK
