"""chv/ice/lib.sh need_space with a fake lfs on PATH."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parents[1] / "chv/ice/lib.sh"
GIB = 1048576  # KiB

# lib.sh runs on the Linux cluster and calls coreutils `timeout`, which macOS lacks.
pytestmark = pytest.mark.skipif(shutil.which("timeout") is None, reason="needs coreutils timeout (Linux)")


def sh(tmp_path, script, used_kib=None, limit_kib=300 * GIB, star=""):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    body = 'echo "lfs quota: cannot connect"; exit 1\n' if used_kib is None else (
        'echo "Disk quotas for usr x (uid 1):"\n'
        'echo "      Filesystem  kbytes   bquota  blimit  bgrace   files   iquota  ilimit  igrace"\n'
        f'echo "   /storage/ice1 {used_kib}{star} {limit_kib} {limit_kib}       -  10 1000000 1000000       -"\n')
    (bindir / "lfs").write_text("#!/bin/bash\n" + body)
    (bindir / "lfs").chmod(0o755)
    (bindir / "sleep").write_text("#!/bin/bash\n")  # no retry delays in tests
    (bindir / "sleep").chmod(0o755)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "DATA": str(tmp_path), "SLURM_JOB_ID": "1"}
    p = subprocess.run(["bash", "-c", f'source "{LIB}"; {script}'], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout


def test_enough_space_passes(tmp_path):
    rc, out = sh(tmp_path, "need_space 40; echo RAN", used_kib=250 * GIB)
    assert rc == 0 and "RAN" in out and "50 GiB free" in out


def test_too_little_space_refuses(tmp_path):
    rc, out = sh(tmp_path, "need_space 40; echo RAN", used_kib=280 * GIB)
    assert rc == 1 and "RAN" not in out and "REFUSED: 20 GiB free" in out


def test_over_quota_with_star_refuses(tmp_path):
    rc, out = sh(tmp_path, "need_space 1; echo RAN", used_kib=301 * GIB, star="*")
    assert rc == 1 and "RAN" not in out and "REFUSED" in out


def test_unreadable_quota_refuses(tmp_path):
    rc, out = sh(tmp_path, "need_space 1; echo RAN")
    assert rc == 1 and "RAN" not in out and "cannot read the quota" in out


def test_check_can_be_disabled(tmp_path):
    rc, out = sh(tmp_path, "CHV_QUOTA_CHECK=0; need_space 1000; echo RAN")
    assert rc == 0 and "RAN" in out
