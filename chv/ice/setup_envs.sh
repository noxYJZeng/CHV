#!/usr/bin/env bash
# One-time environment setup on ICE (login node is fine; no GPU needed). Mirrors SEED's README.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$CHV_ROOT"

conda create -n "$CONDA_SEED" python==3.12 -y
conda run -n "$CONDA_SEED" pip install vllm==0.11.0
conda run -n "$CONDA_SEED" pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
conda run -n "$CONDA_SEED" pip install -e .
conda run -n "$CONDA_SEED" pip install peft pytest

conda create -n "$CONDA_RETRIEVER" python=3.10 -y
conda install -n "$CONDA_RETRIEVER" numpy==1.26.4 -y
conda run -n "$CONDA_RETRIEVER" pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
conda run -n "$CONDA_RETRIEVER" pip install transformers datasets pyserini huggingface_hub uvicorn fastapi
conda install -n "$CONDA_RETRIEVER" faiss-gpu==1.8.0 -c pytorch -c nvidia -y

conda run -n "$CONDA_SEED" python -m pytest tests_chv -q   # CPU sanity check
