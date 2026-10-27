#!/usr/bin/env bash
#SBATCH -J chv-grpo
#SBATCH -p ice-gpu
#SBATCH -c 16
#SBATCH --gres=gpu:h200:4
#SBATCH --mem=240G
#SBATCH -t 04:00:00
#SBATCH -o slurm-%x-%j.out
# SEED-schedule GRPO baseline with this repo's verl (full fine-tuning, FSDP actor, vLLM rollout with weight sync).
# Hyper-parameters follow SEED's search recipe (examples/seed_trainer/_common/search.sh) and the repo's Qwen3-1.7B
# search launcher (examples/gigpo_trainer/run_search_qwen3.sh): Search-R1 train.parquet minus the sealed v2_confirm
# pool (TRAIN_DIR, built by chv/scripts/make_train_manifest.py: 169,615 - 1,200 = 168,415), 150 updates x
# 128 questions x 8 rollouts, lr 1e-6 (warmup 0.1), ppo_mini_batch 512, KL loss 0.001 low_var_kl, invalid-action
# penalty 0.01, 4 actions, history 4, prompt 4096 / response 512, enable_thinking=False. Advantage: plain GRPO.
# No validation inside training (test_freq -1); the final checkpoint is merged and evaluated with
# chv/scripts/eval_full.py (all 51,713 test records, temperature 0.4).
#
#   RUN=<name> INIT=<hf model dir> sbatch chv/ice/grpo_seed.sbatch      (normally via chv/ice/submit_grpo.sh)
#
# One run spans several jobs (4 GPUs x 4 h = 16 GPU-h each). A job resumes from the tracked checkpoint and stops on
# a checkpoint before its time limit (TRAIN_DEADLINE_TS). Guards (chv/ice/grpo_guard.sh): arguments and content
# fingerprints (training parquet, initial model, code) must match the run's first job; a finished run exits at
# once; an interrupted save is set aside and an unrecoverable state stops the job instead of retraining. Every exit
# after the start writes a record to cost.jsonl; after a failed record the chain stops until that job is
# acknowledged (CHAIN_ACK_FAILURE=<job id>).
# The world size must stay 4 across jobs (FSDP shards are per rank); H100 and H200 copies may be queued at once.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"; cd "$CHV_ROOT"; source chv/ice/lib.sh
race_twins
: "${RUN:?set RUN}" "${INIT:?set INIT}"
N_GPUS=4
TOTAL_STEPS=${TOTAL_STEPS:-150}
SAVE_FREQ=${SAVE_FREQ:-10}
MICRO=${MICRO:-16}          # SEED: ppo_micro_batch_size_per_gpu 16, log_prob micro 32
TRAIN_DIR=${TRAIN_DIR:-$DATA/chv/train_manifests/minus_v2_confirm}
RD="$DATA/chv/runs/grpo_seed/$RUN"; CK="$RD/checkpoints"
mkdir -p "$RD"
# Only one job writes a run: the H100/H200 copy that starts second (or any other job) exits here.
lock_or_exit "$RD"

# Chain stop: the previous job of this run failed and has not been acknowledged.
if [ -s "$RD/cost.jsonl" ] && ! tail -1 "$RD/cost.jsonl" | /usr/bin/grep -q '"rc": 0'; then
  failed=$(tail -1 "$RD/cost.jsonl" | sed 's/.*"job": "\([0-9]*\)".*/\1/')
  if [ "${CHAIN_ACK_FAILURE:-}" != "$failed" ]; then
    echo "STOPPED: previous job of $RUN failed: $(tail -1 "$RD/cost.jsonl") (CHAIN_ACK_FAILURE=$failed to continue)"; exit 1
  fi
  echo "failure of job $failed acknowledged"
fi
PHASE=setup; T0=$(date +%s)
_record() {  # one line per job exit (also when nvidia-smi or anything else fails): phase, exit code, wall, hardware
  local rc=$? gpu latest
  set +e +o pipefail
  gpu=$(timeout 30 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '"')
  latest=$(tr -dc '0-9' < "$CK/latest_checkpointed_iteration.txt" 2>/dev/null)
  printf '{"job": "%s", "phase": "%s", "rc": %d, "wall_s": %d, "gpus": %d, "gpu": "%s", "latest": "%s"}\n' \
      "$SLURM_JOB_ID" "$PHASE" "$rc" "$(( $(date +%s) - T0 ))" "$N_GPUS" "${gpu:-unknown}" "$latest" >> "$RD/cost.jsonl"
  _chv_cleanup
}
trap _record EXIT
[ "$(nvidia-smi -L | wc -l)" -eq "$N_GPUS" ] || { echo "expected $N_GPUS GPUs"; exit 1; }
# A checkpoint of Qwen3-1.7B on 4 ranks (model + optimizer shards) is ~10.5 GiB; at most 2 are kept.
PHASE=quota
n_ck=$(find "$CK" -maxdepth 1 -name 'global_step_*' -type d 2>/dev/null | wc -l)
need_space $(( 11 * (n_ck < 2 ? 2 - n_ck : 0) + 3 ))
PHASE=setup

# Training data: the manifest's parquet, verified against its recorded hash.
TRAIN_PARQUET="$TRAIN_DIR/train.parquet"
want=$("$PY_CHV" -c "import json,sys; print(json.load(open(sys.argv[1]))['output_sha256'])" "$TRAIN_DIR/manifest.json")
[ "$(sha256sum "$TRAIN_PARQUET" | cut -d' ' -f1)" = "$want" ] || { echo "training parquet does not match its manifest"; exit 1; }

# H100 (80 GB): vLLM 0.45 of the card; H200: 0.55. Affects speed only.
mem_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
UTIL=${VLLM_UTIL:-$([ "$mem_mb" -lt 100000 ] && echo 0.45 || echo 0.55)}

ARGS=(
  algorithm.adv_estimator=grpo
  data.train_files="$TRAIN_PARQUET"
  data.val_files="$DATA/searchR1/test.parquet"
  data.train_batch_size=128
  data.val_batch_size=128
  data.max_prompt_length=4096
  data.max_response_length=512
  data.filter_overlong_prompts=True
  data.truncation=left
  data.return_raw_chat=True
  +data.apply_chat_template_kwargs.enable_thinking=False
  actor_rollout_ref.model.path="$INIT"
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.actor.ppo_mini_batch_size=512
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef=0.001
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.fsdp_config.param_offload=False
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$((2 * MICRO))
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.enable_chunked_prefill=False
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0.4
  actor_rollout_ref.rollout.val_kwargs.do_sample=True
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$((2 * MICRO))
  actor_rollout_ref.ref.fsdp_config.param_offload=True
  actor_rollout_ref.actor.use_invalid_action_penalty=True
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.01
  algorithm.use_kl_in_reward=False
  algorithm.gamma=0.95
  env.history_length=4
  env.env_name=search
  env.seed=0
  env.max_steps=4
  env.rollout.n=8
  trainer.critic_warmup=0
  trainer.logger=[console]
  trainer.project_name=chv_grpo_seed
  trainer.experiment_name="$RUN"
  trainer.n_gpus_per_node=$N_GPUS
  trainer.nnodes=1
  trainer.save_freq="$SAVE_FREQ"
  trainer.max_actor_ckpt_to_keep=2  # the previous checkpoint survives while the next one is written
  trainer.test_freq=-1
  trainer.total_training_steps="$TOTAL_STEPS"
  trainer.val_before_train=False
  trainer.resume_mode=auto
  trainer.default_local_dir="$CK"
)
# The GPU type, the vLLM memory fraction and the search URL may differ between jobs of one run (speed only); the
# arguments and the content fingerprints must match the run's first job (chv/ice/grpo_guard.sh).
PHASE=guard
source chv/ice/grpo_guard.sh
tree_sha() { (cd "$1" && find . -type f \( -name '*.json' -o -name '*.safetensors' -o -name '*.txt' -o -name '*.model' \) \
  -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1); }
code_sha() { find verl agent_system chv -type f \( -name '*.py' -o -name '*.sh' -o -name '*.sbatch' -o -name '*.yaml' \) \
  -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1; }
{ printf '%s\n' "${ARGS[@]}"
  echo "#fp train_parquet_sha256=$want"
  echo "#fp init_sha=$(tree_sha "$INIT")"
  echo "#fp retriever=$(stat -c '%n:%s:%Y' "$SEARCHR1_DIR/e5_Flat.index" "$SEARCHR1_DIR/wiki-18.jsonl" | tr '\n' ' ')"
  echo "#fp code_sha=$(code_sha)"; } > "$RD/args_job$SLURM_JOB_ID.txt"
set +e; grpo_guard "$RD" "$N_GPUS" "$TOTAL_STEPS" "$RD/args_job$SLURM_JOB_ID.txt"; g=$?; set -e
rm -f "$RD/args_job$SLURM_JOB_ID.txt"
[ "$g" -eq 3 ] && { PHASE=finished; exit 0; }
[ "$g" -eq 0 ] || exit 1

end=$(scontrol show job "$SLURM_JOB_ID" | tr ' ' '\n' | /usr/bin/grep '^EndTime=' | cut -d= -f2)
export TRAIN_DEADLINE_TS=$(date -d "$end" +%s) TRAIN_TIME_RESERVE_S=${TRAIN_TIME_RESERVE_S:-600}
export TRAIN_STEP_LOG="$RD/step_log.jsonl" PYTHONPATH="$CHV_ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN TMPDIR=/tmp RAY_DEDUP_LOGS=0
ulimit -u 65536 || true

PHASE=retriever
if [ -n "${REUSE_SEARCH_URL:-}" ]; then export SEARCH_URL=$REUSE_SEARCH_URL  # acceptance test: one retriever for all runs
else start_retriever "$(seq -s, 0 $((N_GPUS - 1)))"; fi   # index sharded over the 4 GPUs (~8 GB each)
PHASE=train
set +e
"$PY_CHV" -m verl.trainer.main_ppo "${ARGS[@]}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="$UTIL" \
    env.search.search_url="$SEARCH_URL" 2>&1 | tee -a "$RD/train-$SLURM_JOB_ID.log"
rc=${PIPESTATUS[0]}
set -e
exit "$rc"
