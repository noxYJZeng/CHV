import json
import subprocess
import sys

import numpy as np

from chv.fork import Fork, Sibling


def test_analyze_ha_cli(tmp_path):
    rng = np.random.default_rng(0)
    bank, deltas = tmp_path / "bank.jsonl", tmp_path / "deltas.jsonl"
    with bank.open("w") as fb, deltas.open("w") as fd:
        for i in range(30):
            R = rng.integers(0, 2, size=(8, 8)).astype(float)
            sibs = [Sibling(response=f"<search>{k}</search>", action=f"<search>{k}</search>", returns=R[k].tolist())
                    for k in range(8)]
            src = "nq" if i % 2 else "hotpotqa"
            fk = Fork(fork_id=f"q{i}@0", qid=f"q{i}", data_source=src, turn_index=0, state={}, prompt="p", siblings=sibs)
            fb.write(json.dumps(fk.to_dict()) + "\n")
            G = R.mean(1)
            for w in ("chv_s17", "chv_s29", "chv_s43"):
                fd.write(json.dumps({"writer": w, "fork_id": fk.fork_id, "deltas": (G + rng.normal(0, .01, 8)).tolist()}) + "\n")
            fd.write(json.dumps({"writer": "sft", "fork_id": fk.fork_id, "deltas": rng.normal(size=8).tolist()}) + "\n")
    out = subprocess.run([sys.executable, "-m", "chv.scripts.analyze_ha", "--bank", str(bank), "--deltas", str(deltas),
                          "--chv", "chv_s17", "chv_s29", "chv_s43", "--baseline", "sft", "--B", "200",
                          "--reliability_ok"], capture_output=True, text=True, check=True)
    rep = json.loads(out.stdout)
    assert rep["n_states"] == 30 and rep["decision"] == "supported" and rep["delta_ha"] > 0.08
