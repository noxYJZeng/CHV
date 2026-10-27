import json
import os
import subprocess
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "chv/ice/grpo_guard.sh"


def guard(rd, args_text, total=150, n=4, env=None):
    args = Path(rd).parent / "args.txt"
    args.write_text(args_text)
    p = subprocess.run(["bash", "-c", f'source "{GUARD}"; grpo_guard "{rd}" {n} {total} "{args}"'],
                       capture_output=True, text=True, env={**os.environ, **(env or {})})
    return p.returncode, p.stdout


def make_ckpt(rd, step, n=4, missing=None, track=True):
    d = Path(rd) / "checkpoints" / f"global_step_{step}"
    (d / "actor").mkdir(parents=True)
    for r in range(n):
        for k in ("model", "optim", "extra_state"):
            if missing != (k, r):
                (d / "actor" / f"{k}_world_size_{n}_rank_{r}.pt").write_text("x")
    if missing != "data":
        (d / "data.pt").write_text("x")
    if track:
        (Path(rd) / "checkpoints" / "latest_checkpointed_iteration.txt").write_text(str(step))
    return d


def log_steps(rd, steps):
    with open(Path(rd) / "step_log.jsonl", "a") as f:
        for s in steps:
            f.write(json.dumps({"step": s}) + "\n")


CFG = "a=1\n#fp train_parquet_sha256=t\n#fp init_sha=i\n#fp code_sha=c1\n"


def test_fresh_run_stores_config(tmp_path):
    rd = tmp_path / "run"
    rc, out = guard(rd, CFG)
    assert rc == 0 and (rd / "config.txt").read_text() == CFG


def test_changed_arguments_or_content_are_refused(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    assert guard(rd, CFG.replace("a=1", "a=2"))[0] == 1
    assert guard(rd, CFG.replace("init_sha=i", "init_sha=j"))[0] == 1
    rc, out = guard(rd, CFG.replace("code_sha=c1", "code_sha=c2"))
    assert rc == 1 and "REFUSED" in out


def test_code_change_only_with_explicit_allowance(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    rc, out = guard(rd, CFG.replace("code_sha=c1", "code_sha=c2"), env={"ALLOW_CODE_CHANGE": "1"})
    assert rc == 0 and "code_sha=c2" in (rd / "code_history.txt").read_text()
    rc, _ = guard(rd, CFG.replace("init_sha=i", "init_sha=j"), env={"ALLOW_CODE_CHANGE": "1"})
    assert rc == 1


def test_resume_from_tracker_sets_aside_interrupted_save_and_keeps_fallback(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    make_ckpt(rd, 10)
    make_ckpt(rd, 20)
    make_ckpt(rd, 30)
    make_ckpt(rd, 40, missing=("optim", 3), track=False)  # killed mid-save: tracker still says 30
    log_steps(rd, range(1, 36))
    rc, out = guard(rd, CFG)
    ck = rd / "checkpoints"
    assert rc == 0 and "resuming at 30/150" in out and "fallback checkpoint 20" in out
    assert (ck / "global_step_30").exists() and (ck / "global_step_20").exists()
    assert not (ck / "global_step_10").exists()
    assert not (ck / "global_step_40").exists() and len(list(ck.glob("global_step_40.partial.*"))) == 1
    steps = [json.loads(l)["step"] for l in open(rd / "step_log.jsonl")]
    assert steps == list(range(1, 31))
    discarded = [json.loads(l)["step"] for f in rd.glob("step_log.discarded.*.jsonl") for l in open(f)]
    assert discarded == list(range(31, 36))


def test_complete_dir_above_tracker_is_not_trusted(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    make_ckpt(rd, 10)
    make_ckpt(rd, 20, track=False)  # files complete but the tracker was never updated
    rc, out = guard(rd, CFG)
    assert rc == 0 and "resuming at 10/150" in out
    assert len(list((rd / "checkpoints").glob("global_step_20.partial.*"))) == 1


def test_missing_tracker_stops(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    make_ckpt(rd, 10, track=False)
    rc, out = guard(rd, CFG)
    assert rc == 1 and "STOPPED" in out and (rd / "checkpoints" / "global_step_10").exists()


def test_incomplete_tracked_checkpoint_stops(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    make_ckpt(rd, 10, missing="data")
    rc, out = guard(rd, CFG)
    assert rc == 1 and "STOPPED" in out and (rd / "checkpoints" / "global_step_10").exists()


def test_logged_steps_without_checkpoint_stop_instead_of_retraining(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    log_steps(rd, [1, 2, 3])
    rc, out = guard(rd, CFG)
    assert rc == 1 and "STOPPED" in out


def test_finished_run_exits(tmp_path):
    rd = tmp_path / "run"
    guard(rd, CFG)
    make_ckpt(rd, 150)
    rc, out = guard(rd, CFG)
    assert rc == 3 and "already finished" in out
