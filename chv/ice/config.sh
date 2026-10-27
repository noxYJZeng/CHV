# Shared settings for the ICE job scripts (values checked on ICE on 2026-10-03).
# Submit every job from the repository root: `cd $CHV_ROOT && sbatch chv/ice/<job>.sbatch`.
# The checkout this config.sh belongs to (jobs source "$SLURM_SUBMIT_DIR/chv/ice/config.sh"), so a job always runs
# the code it was submitted from, never another checkout (e.g. ~/scratch/CHV vs a worktree).
export CHV_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export DATA=${DATA:-$HOME/scratch/chv_data}                     # banks, runs, eval outputs, pi_0
export SEARCHR1_DIR=${SEARCHR1_DIR:-$HOME/scratch/data/searchR1} # existing e5_Flat.index + wiki-18.jsonl
export ENVS=${ENVS:-$HOME/scratch/conda-envs}
export PY_CHV=${PY_CHV:-$ENVS/sdar/bin/python}                  # existing sdar env (vllm 0.11.0, peft, ray); no install:
#   jobs run from the repo root, so this repo's verl/seed/agent_system shadow any installed copies
export PY_RET=${PY_RET:-$ENVS/retriever/bin/python}             # faiss 1.8.0, torch 2.6
export PI0=${PI0:-$DATA/models/qwen3-1.7b-chv-sft}
export BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-1.7B}
export HF_HOME=${HF_HOME:-$HOME/scratch/.cache/huggingface}
export ANNOTATOR_MODEL=${ANNOTATOR_MODEL:-Qwen/Qwen3-8B}       # local warm-start annotator (no API)
# QOS coc-ice limits (2026-10-12): at most 960 GPU-minutes per job (GPUs x time limit) and 1920 GPU-minutes of
# remaining time across a user's running jobs, so time limits are kept close to the expected run time.
export RETURNS=${RETURNS:-f1}   # sibling returns for writer reward and HA (amendment 1, 2026-10-12; preregistered: em)
