"""chv/ice/lib.sh run_lock / lock_or_exit with a fake squeue on PATH."""

import os
import subprocess
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "chv/ice/lib.sh"


def sh(tmp_path, script, job="100", states=None, squeue_fails=False):
    """Run ``script`` after sourcing lib.sh; ``states``: job id -> squeue state (absent = invalid job id)."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    states = states or {}
    cases = "".join(f'  {j}) echo {s}; exit 0 ;;\n' for j, s in states.items())
    fail = 'echo "slurm_load_jobs error: Socket timed out"; exit 1\n' if squeue_fails else ""
    (bindir / "squeue").write_text(
        "#!/bin/bash\n" + fail + 'j=""; while [ $# -gt 0 ]; do [ "$1" = -j ] && j=$2; shift; done\n'
        f'case "$j" in\n{cases}  *) echo "slurm_load_jobs error: Invalid job id specified"; exit 1 ;;\nesac\n')
    (bindir / "squeue").chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "SLURM_JOB_ID": job, "DATA": str(tmp_path)}
    p = subprocess.run(["bash", "-c", f'source "{LIB}"; {script}'], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout


def test_acquire_and_release(tmp_path):
    d = tmp_path / "run"
    rc, out = sh(tmp_path, f'run_lock "{d}"; echo rc=$?; cat "{d}/.lock/owner"')
    assert "rc=0" in out and out.strip().endswith("100")
    assert not (d / ".lock").exists()  # released by the EXIT trap


def test_second_copy_exits_quietly_while_owner_runs(tmp_path):
    d = tmp_path / "run"
    (d / ".lock").mkdir(parents=True)
    (d / ".lock" / "owner").write_text("99\n")
    rc, out = sh(tmp_path, f'lock_or_exit "{d}"; echo SHOULD_NOT_RUN', states={"99": "RUNNING"})
    assert rc == 0 and "SHOULD_NOT_RUN" not in out and "held by running job 99" in out
    assert (d / ".lock" / "owner").read_text().strip() == "99"  # not touched


def test_stale_lock_of_finished_job_is_taken_over(tmp_path):
    d = tmp_path / "run"
    (d / ".lock").mkdir(parents=True)
    (d / ".lock" / "owner").write_text("99\n")
    rc, out = sh(tmp_path, f'lock_or_exit "{d}"; echo got; cat "{d}/.lock/owner"')
    assert rc == 0 and "got" in out and out.strip().endswith("100") and "taken over" in out
    assert list(d.glob(".lock.stale.100.*"))


def test_unqueryable_owner_refuses(tmp_path):
    d = tmp_path / "run"
    (d / ".lock").mkdir(parents=True)
    (d / ".lock" / "owner").write_text("99\n")
    rc, out = sh(tmp_path, f'lock_or_exit "{d}"; echo SHOULD_NOT_RUN', squeue_fails=True)
    assert rc == 1 and "SHOULD_NOT_RUN" not in out and (d / ".lock" / "owner").read_text().strip() == "99"


def test_lock_left_by_same_job_is_reacquired(tmp_path):
    d = tmp_path / "run"
    (d / ".lock").mkdir(parents=True)
    (d / ".lock" / "owner").write_text("100\n")
    rc, out = sh(tmp_path, f'run_lock "{d}"; echo rc=$?')
    assert "rc=0" in out
