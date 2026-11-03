#!/usr/bin/env bash
# Check (no install, no clone): the existing sdar env imports this repo's code when run from the repo root.
# Unit tests run locally (python -m pytest tests_chv); the sdar env is left unmodified.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/config.sh
"$PY_CHV" - <<'PY'
import vllm, peft, torch, transformers
import chv.writer_trainer, seed.prompting, verl.trainer.ppo.core_algos as c
import os
assert c.__file__.startswith(os.getcwd() + "/"), c.__file__  # this checkout's verl, not an installed copy
print("ok: vllm", vllm.__version__, "peft", peft.__version__, "torch", torch.__version__, "verl from", c.__file__)
PY
