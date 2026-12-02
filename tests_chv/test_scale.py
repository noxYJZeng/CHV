"""Model-scale extension (chv/scale/): submission chain, throughput projection and the comparison table."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUB = """#!/bin/bash
n=$(cat "$SB_CNT" 2>/dev/null || echo 100); n=$((n+1)); echo $n > "$SB_CNT"
echo "$n STAGE=${STAGE:-} MODE=${MODE:-} SEED=${SEED:-} UPDATES=${UPDATES:-} TAG=${TAG:-} SPLIT=${SPLIT:-} $*" >> "$SB_LOG"
echo $n
"""


def submit(tmp_path, scale, phase, start_at=None):
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "sbatch").write_text(STUB)
    (bin_ / "sbatch").chmod(0o755)
    data = tmp_path / "data"
    for f in ("chv/splits.json", "chv/runs/writer_chv_s17_profile/update_5/adapter_model.safetensors",
              "chv/scale_go.txt", "chv/scale_audit_go.txt"):
        (data / f).parent.mkdir(parents=True, exist_ok=True)
        (data / f).touch()
    log = tmp_path / f"sbatch_{phase}.log"
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "SB_CNT": str(tmp_path / "cnt"), "SB_LOG": str(log),
           "SCALE_DATA": str(data), "SCALE": scale, "PHASE": phase}
    if start_at:
        env["START_AT"] = start_at
    subprocess.run(["bash", str(ROOT / "chv/ice/submit_scale.sh")], check=True, capture_output=True, env=env, cwd=ROOT)
    return [l.split() for l in log.read_text().splitlines()]


def test_submit_scale_main_keeps_two_jobs_and_waits_for_all_writers(tmp_path):
    jobs = submit(tmp_path, "8b", "main")
    ids = {j[0]: j for j in jobs}
    writers = [j for j in jobs if "chv/ice/train_writer.sbatch" in j]
    assert len(writers) == 8 * 3  # 8 runs, WRITER_LINKS=3 for 8b
    assert {(w[2], w[3]) for w in writers} == {(f"MODE={m}", f"SEED={s}") for m, s in [
        ("chv", 17), ("chv", 29), ("chv", 43), ("likelihood", 17), ("likelihood", 29), ("likelihood", 43),
        ("same_question", 17), ("trajectory", 17)]}
    assert all("--gres=gpu:h200:1" in w for w in writers)
    # every chain link after the first depends on the previous link; first links of a pair start together
    firsts = [w for w in writers if w[w.index("-J") + 1].endswith("-1")]
    deps = [next(a for a in w if a.startswith("--dependency")) for w in firsts]
    assert len(set(deps)) == 4 and all(deps.count(d) == 2 for d in deps)
    ev = next(j for j in jobs if "chv/ice/eval_ha.sbatch" in j)
    finals = next(a for a in ev if a.startswith("--dependency=afterok:")).split(":")[1:]
    assert len(finals) == 8 and all(ids[f][ids[f].index("-J") + 1].endswith("-3") for f in finals)
    assert any("chv/ice/post_audit_masked.sbatch" in j for j in jobs) and any("chv/ice/post_audit_power.sbatch" in j for j in jobs)


def test_submit_scale_start_at_and_audit(tmp_path):
    jobs = submit(tmp_path, "4b", "main", start_at="dev")
    assert [j[-1] for j in jobs] == ["chv/ice/eval_ha.sbatch", "chv/ice/controls.sbatch", "chv/ice/post_audit_masked.sbatch",
                                     "chv/ice/post_audit_power.sbatch"]
    jobs = submit(tmp_path, "4b", "warmstart")
    assert [j[-1] for j in jobs][-1] == "chv/ice/train_writer.sbatch" and "UPDATES=5" in jobs[-1] and "TAG=_profile" in jobs[-1]
    sft = next(j for j in jobs if j[-1] == "chv/ice/sft.sbatch")
    assert "--gres=gpu:h200:1" in sft
    assert submit(tmp_path, "4b", "audit")[0][-1] == "chv/ice/scale_audit.sbatch"


def test_scale_scripts_parse():
    for f in ("submit_scale.sh", "scale.sh", "scale_audit.sbatch", "collect_scale.sh", "banks.sbatch"):
        subprocess.run(["bash", "-n", str(ROOT / "chv/ice" / f)], check=True)


def test_scale_profile_projection(tmp_path):
    from chv.scripts.scale_profile import project

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/scale_jobs.txt").write_text(
        "== x\n" + "".join(f"{s} {i}\n" for i, s in enumerate(["smoke", "wsdata", "sft", "bank-pilot", "bank-train", "profile"], 1)))
    sacct = tmp_path / "sacct.txt"
    sacct.write_text("1|COMPLETED|1500|gres/gpu:h200=1\n2|COMPLETED|2400|cpu=16,gres/gpu=2\n3|COMPLETED|3000|gres/gpu=2\n"
                     "4|COMPLETED|1800|gres/gpu=1\n5|COMPLETED|3600|gres/gpu=1\n6|COMPLETED|2400|gres/gpu=1\n")
    run = tmp_path / "chv/runs/writer_chv_s17_profile"
    run.mkdir(parents=True)
    (run / "log.jsonl").write_text("".join(json.dumps({"update": i, "seconds": 400.0}) + "\n" for i in range(5)))
    p = project("8b", tmp_path, str(sacct), ROOT)
    rows = {r["item"]: r for r in p["rows"]}
    assert rows["wsdata"]["gpu_h"] == 2 * 2400 / 3600
    assert abs(rows["bank-audit"]["gpu_h"] - 3600 / 2560 * 4800 / 3600) < 1e-9
    chv_h = (2400 - 5 * 400 + 100 * 400) / 3600
    assert abs(rows["writer-chv x3"]["gpu_h"] - 3 * chv_h) < 1e-9 and rows["writer-chv x3"]["links_per_run"] == 1
    assert p["go"] and p["total_gpu_h"] == sum(r["gpu_h"] for r in p["rows"])


def test_scale_tables_adds_a_column_per_scale(tmp_path):
    R = tmp_path / "results"
    shutil.copytree(ROOT / "results", R, ignore=shutil.ignore_patterns("figures", "*.parquet", "scale_*"))
    S = R / "scale_4b"  # a fake scale with the layout collect_scale.sh writes, filled with 1.7B replication reports
    shutil.copytree(R / "replication/audit", S / "audit/primary")
    shutil.copytree(R / "audit_final/diag", S / "audit/controls")
    (S / "dev").mkdir()
    shutil.copy(R / "replication/dev/report_primary_f1.json", S / "dev/report_f1.json")
    shutil.copytree(R / "banks", S / "banks", ignore=shutil.ignore_patterns("*.jsonl"))
    for k in (17, 29, 43):
        shutil.copytree(R / f"writer_runs/writer_chv_s{k}_fixbank", S / f"writer_runs/writer_chv_s{k}")
    (S / "compute").mkdir()
    (S / "compute/jobs.tsv").write_text("job_id\tname\tstate\telapsed_s\talloc_tres\tstart\n1\tx\tCOMPLETED\t7200\tgres/gpu=2\t-\n")
    out = tmp_path / "t.md"
    subprocess.run([sys.executable, "-m", "chv.scripts.scale_tables", "--results", str(R), "--out", str(out)],
                   check=True, capture_output=True, cwd=ROOT)
    text = out.read_text()
    assert "| | 1.7B preregistered audit | 1.7B corrected bank | Qwen3-4B |" in text.replace("|  |", "| |")
    assert "| Delta_HA (CHV - SFT) [95% CI] | -0.0161 [-0.0346, -0.0001] | -0.0170 [-0.0307, -0.0038] | -0.0170 [-0.0307, -0.0038] |" in text
    assert "| GPU-hours (all jobs) | 40.1 | n/a | 4.0 |" in text
