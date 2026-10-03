#!/usr/bin/env bash
# One-time setup on the ICE login node (no GPU). Clones the existing sdar env so that project is untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/config.sh
module load anaconda3/2023.03
[ -d "$ENVS/chv" ] || conda create -y -p "$ENVS/chv" --clone "$ENVS/sdar"
"$PY_CHV" -m pip install -e . --no-deps          # SEED code, keeping the sdar package versions
"$PY_CHV" -m pip install pytest
"$PY_CHV" -c "import vllm, peft, torch, transformers; print('vllm', vllm.__version__, 'peft', peft.__version__, 'torch', torch.__version__)"
"$PY_CHV" -m pytest tests_chv -q                 # CPU unit tests
