#!/usr/bin/env bash
#SBATCH -J chv-grpo-accept
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH --gres=gpu:h200:4
#SBATCH --mem=240G
#SBATCH -t 03:00:00
#SBATCH -o slurm-%x-%j.out
# Engineering acceptance for chv/ice/grpo_seed.sbatch before any real run (full SEED batch 128 x 8, 4 GPUs):
#   A : 20-step schedule (2 warmup steps), stopped after step 2 (TRAIN_STOP_AFTER_STEP), checkpoint at step 2;
#   A': same run resumed, stopped after step 4;
#   B : same schedule uninterrupted to step 4 (reference);
#   guard: A with a changed argument must be refused before training (the finished-run exit and the partial-
#   checkpoint handling are covered by tests_chv/test_grpo_guard.py).
# chv/scripts/grpo_acceptance.py then checks: full-parameter updates reach every tensor; vLLM serves exactly the
# actor weights after every sync; the resume restores step, optimizer, scheduler, RNG, weights and data cursor
# (A' steps 3-4 = B steps 3-4 questions and lr), and that B's step-4 checkpoint merges into a loadable HF model
# whose weights are plausible (chv/scripts/check_merged.py) and which completes a 3-per-set smoke evaluation. The job exits non-zero (Slurm FAILED) unless every check passes;
# each run's exit code is printed as "=== <run> rc=<n>" and checked too. Needs the training manifest
# (chv/ice/train_manifest.sbatch).
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
race_twins
need_space 40   # 3 checkpoints (~10.5 GiB each) + merged model
ACC="$DATA/chv/runs/grpo_seed/accept_$SLURM_JOB_ID"; mkdir -p "$ACC"
start_retriever 0,1,2,3
export REUSE_SEARCH_URL=$SEARCH_URL INIT=${INIT:-$HOME/scratch/models/Qwen3-1.7B} TOTAL_STEPS=20 SAVE_FREQ=100
run() {  # <run name> [stop after step]
  local name=$1 stop=${2:-}
  echo "=== $name stop=${stop:-none}"
  RUN="accept_$SLURM_JOB_ID/$name" TRAIN_STOP_AFTER_STEP=$stop TRAIN_SYNC_CHECK_DIR="$ACC/$name/sync" \
      bash chv/ice/grpo_seed.sbatch && echo "=== $name rc=0" || echo "=== $name rc=$?"
}
run a 2
run a 4
run b 4
echo "=== guard: changed argument"; SAVE_FREQ=50 run a 6
# merge path: B's step-4 checkpoint -> HF model, weight sanity against the initial model, 3-per-set smoke eval
echo "=== merge"
set +e
"$PY_CHV" scripts/model_merger.py merge --backend fsdp --local_dir "$ACC/b/checkpoints/global_step_4/actor" \
    --target_dir "$ACC/b/hf_step4" \
  && "$PY_CHV" -m chv.scripts.check_merged --merged "$ACC/b/hf_step4" --base "$INIT" --out "$ACC/merge_check.json" \
  && CHV_VLLM_GPU_UTIL=0.30 "$PY_CHV" -m chv.scripts.eval_full --test_parquet "$DATA/searchR1/test.parquet" \
       --model "$ACC/b/hf_step4" --search_url "$SEARCH_URL" --out "$ACC/b/smoke_eval" --limit 3
echo "=== merge rc=$?"
set -e
set +e
"$PY_CHV" -m chv.scripts.grpo_acceptance --a "$ACC/a" --b "$ACC/b" --slurm_log "slurm-$SLURM_JOB_NAME-$SLURM_JOB_ID.out" \
    --out "$ACC/acceptance.json"
verdict=$?
echo "=== acceptance verdict rc=$verdict"
# Passed: the evidence is the log, acceptance.json, sync/ and step logs; free the ~35 GiB of weights for the real run.
# Failed: keep everything for diagnosis.
if [ "$verdict" -eq 0 ]; then
  find "$ACC" -name '*.pt' -delete; rm -rf "$ACC/b/hf_step4"; echo "=== weights removed: $(du -sh "$ACC" | cut -f1) left"
fi
exit "$verdict"
