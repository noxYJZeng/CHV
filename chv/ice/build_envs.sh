#!/usr/bin/env bash
# Build the two environments of chv/ice/config.sh in your own account, with the package versions of the 1.7B run
# (chv/scale/versions/, exported by chv/ice/export_envs.sh). Run from the repository root:
#   sbatch -p ice-cpu -c 8 --mem=32G -t 03:00:00 -o slurm-envs-%j.out --wrap "bash chv/ice/build_envs.sh"
# About 20 GB in $ENVS (default ~/scratch/conda-envs); afterwards `bash chv/ice/setup_envs.sh` must print "ok: vllm".
# DRY_RUN=1 only resolves the pip requirements (no environment is kept), to check the pins.
set -euo pipefail
cd "$(dirname "$0")/../.."
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load anaconda3
ENVS=${ENVS:-$HOME/scratch/conda-envs}
export PIP_NO_CACHE_DIR=1 CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-$HOME/scratch/.conda-pkgs}
mkdir -p "$ENVS"
if [ "${DRY_RUN:-0}" = 1 ]; then ENVS=$(mktemp -d "$HOME/scratch/envcheck.XXXX"); trap 'rm -rf "$ENVS"' EXIT; fi
# pip pins without the local editable installs and conda-built file:// entries
pins() { /usr/bin/grep -v -E '^(-e |#|Python )| @ file://' "chv/scale/versions/$1.txt" | /usr/bin/grep -v -E "^(${2:-NONE})=="; }

# ---- sdar: Python 3.12, vLLM 0.11.0 (torch 2.8.0), peft, flash-attn; this repo's verl/seed shadow installed copies
[ -e "$ENVS/sdar" ] && [ "${DRY_RUN:-0}" != 1 ] && { echo "$ENVS/sdar exists; remove it or set ENVS"; exit 1; }
conda create -y -q -p "$ENVS/sdar" python=3.12.14
P="$ENVS/sdar/bin/python -m pip"
if [ "${DRY_RUN:-0}" = 1 ]; then
  $P install -q --dry-run -r <(pins sdar flash_attn) && echo "DRY_RUN sdar: pins resolve"
else
  $P install -q -r <(pins sdar flash_attn)
  $P install -q --no-build-isolation flash-attn==2.8.3.post1
  $P install -q --no-deps -e . -e agent_system/environments/env_package/search/third_party
fi

# ---- retriever: Python 3.10, faiss-gpu 1.8.0 (conda), torch 2.6.0+cu124 (Search-R1 / SEED README recipe)
[ -e "$ENVS/retriever" ] && [ "${DRY_RUN:-0}" != 1 ] && { echo "$ENVS/retriever exists; remove it or set ENVS"; exit 1; }
conda create -y -q -p "$ENVS/retriever" python=3.10.21
R="$ENVS/retriever/bin/python -m pip"
if [ "${DRY_RUN:-0}" = 1 ]; then
  $R install -q --dry-run --extra-index-url https://download.pytorch.org/whl/cu124 -r <(pins retriever "faiss|numpy|mkl_fft|mkl_random") \
      && echo "DRY_RUN retriever: pins resolve"
else
  conda install -y -q -p "$ENVS/retriever" numpy==1.26.4
  $R install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  conda install -y -q -p "$ENVS/retriever" -c pytorch -c nvidia faiss-gpu==1.8.0
  $R install -q --extra-index-url https://download.pytorch.org/whl/cu124 -r <(pins retriever "faiss|numpy|mkl_fft|mkl_random|torch")
  "$ENVS/retriever/bin/python" -c "import faiss, torch; print('ok: faiss', faiss.__version__, 'torch', torch.__version__)"
fi
conda clean -y -q -a   # empty the package cache in $CONDA_PKGS_DIRS (several GB)
echo BUILD_ENVS_DONE
