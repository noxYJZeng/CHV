import subprocess
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "chv/ice/grpo_guard.sh"


def guard(rd, args_text, total=150, n=4):
    args = Path(rd).parent / "args.txt"
    args.write_text(args_text)
    p = subprocess.run(["bash", "-c", f'source "{GUARD}"; grpo_guard "{rd}" {n} {total} "{args}"'],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def make_ckpt(rd, step, n=4, missing=None):
    d = Path(rd) / "checkpoints" / f"global_step_{step}"
    (d / "actor").mkdir(parents=True)
    for r in range(n):
        for k in ("model", "optim", "extra_state"):
            if missing != (k, r):
                (d / "actor" / f"{k}_world_size_{n}_rank_{r}.pt").write_text("x")
    (d / "data.pt").write_text("x")
    return d


def test_fresh_run_stores_config(tmp_path):
    rd = tmp_path / "run"
    rc, out = guard(rd, "a=1\nb=2\n")
    assert rc == 0 and (rd / "config.txt").read_text() == "a=1\nb=2\n"


def test_changed_arguments_are_refused(tmp_path):
    rd = tmp_path / "run"
    guard(rd, "a=1\n")
    rc, out = guard(rd, "a=2\n")
    assert rc == 1 and "REFUSED" in out


def test_resume_keeps_newest_complete_and_sets_tracker(tmp_path):
    rd = tmp_path / "run"
    guard(rd, "a=1\n")
    make_ckpt(rd, 10)
    make_ckpt(rd, 20)
    make_ckpt(rd, 30, missing=("optim", 3))  # killed mid-save
    rc, out = guard(rd, "a=1\n")
    ck = rd / "checkpoints"
    assert rc == 0 and "resuming at 20/150" in out
    assert (ck / "latest_checkpointed_iteration.txt").read_text().strip() == "20"
    assert not (ck / "global_step_10").exists() and (ck / "global_step_20").exists()
    assert not (ck / "global_step_30").exists() and len(list(ck.glob("global_step_30.partial.*"))) == 1


def test_only_partial_checkpoint_starts_from_scratch(tmp_path):
    rd = tmp_path / "run"
    guard(rd, "a=1\n")
    make_ckpt(rd, 10, missing=("model", 0))
    (rd / "checkpoints" / "latest_checkpointed_iteration.txt").write_text("10")
    rc, out = guard(rd, "a=1\n")
    assert rc == 0 and "from scratch" in out
    assert not (rd / "checkpoints" / "latest_checkpointed_iteration.txt").exists()


def test_finished_run_exits(tmp_path):
    rd = tmp_path / "run"
    guard(rd, "a=1\n")
    make_ckpt(rd, 150)
    rc, out = guard(rd, "a=1\n")
    assert rc == 3 and "already finished" in out
