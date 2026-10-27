"""chv/ice/grpo_seed.sbatch up to the training-data check, with fake Slurm/GPU/quota tools (set -euo pipefail).

Regression: job 6626846 exited in the quota step of a fresh run because a `find` on the not yet existing checkpoint
directory failed under pipefail.
"""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GIB = 1048576  # KiB


def run(tmp_path, used_gib=250, ckpts=()):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    tools = {
        "squeue": "exit 0",
        "scancel": "exit 0",
        "nvidia-smi": 'case "$*" in *-L*) for i in 0 1 2 3; do echo "GPU $i: NVIDIA H100"; done ;; '
                      '*) echo "NVIDIA H100 80GB HBM3" ;; esac',
        "lfs": f'echo "   /storage/ice1 {used_gib * GIB} {300 * GIB} {300 * GIB} - 1 1000000 1000000 -"',
    }
    for name, body in tools.items():
        (bindir / name).write_text("#!/bin/bash\n" + body + "\n")
        (bindir / name).chmod(0o755)
    data = tmp_path / "data"
    ck = data / "chv/runs/grpo_seed/r1/checkpoints"
    for s in ckpts:
        (ck / f"global_step_{s}").mkdir(parents=True)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "DATA": str(data), "SLURM_JOB_ID": "500",
           "SLURM_JOB_NAME": "chv-grpo", "SLURM_SUBMIT_DIR": str(ROOT), "RUN": "r1", "INIT": str(tmp_path / "init"),
           "TRAIN_DIR": str(tmp_path / "no_manifest"), "PY_CHV": "python3"}
    p = subprocess.run(["bash", str(ROOT / "chv/ice/grpo_seed.sbatch")], capture_output=True, text=True, env=env)
    recs = [json.loads(line) for line in (data / "chv/runs/grpo_seed/r1/cost.jsonl").read_text().splitlines()]
    return p, recs


def test_fresh_run_passes_quota_check(tmp_path):
    p, recs = run(tmp_path)
    assert "quota: 50 GiB free" in p.stdout, p.stdout + p.stderr
    # stops later, at the missing training manifest, not in the quota step
    assert p.returncode != 0 and recs[-1]["phase"] == "setup" and recs[-1]["job"] == "500"


def test_fresh_run_without_headroom_is_refused(tmp_path):
    p, recs = run(tmp_path, used_gib=290)  # 10 GiB free < 2 checkpoints + 3
    assert "REFUSED: 10 GiB free" in p.stdout and recs[-1]["phase"] == "quota" and recs[-1]["rc"] == 1


def test_run_with_two_checkpoints_needs_little(tmp_path):
    p, recs = run(tmp_path, used_gib=290, ckpts=(10, 20))
    assert "(need 3)" in p.stdout and recs[-1]["phase"] == "setup"
