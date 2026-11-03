#!/usr/bin/env bash
# Record the package versions of the two environments (chv/ice/config.sh) in chv/scale/versions/, for teammates who
# build their own (chv/scale/README_*.md step 1, option B). Login node, no install.
set -euo pipefail
cd "$(dirname "$0")/../.."
source chv/ice/config.sh
mkdir -p chv/scale/versions
for e in sdar retriever; do
  "$ENVS/$e/bin/python" --version > "chv/scale/versions/$e.txt" 2>&1
  "$ENVS/$e/bin/python" -m pip freeze >> "chv/scale/versions/$e.txt"
  conda list -p "$ENVS/$e" --export > "chv/scale/versions/$e.conda.txt" 2>/dev/null || true
done
ls -l chv/scale/versions
