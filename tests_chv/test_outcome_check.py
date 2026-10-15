import json
import subprocess
import sys

import numpy as np

from chv.fork import Fork, Sibling


def test_outcome_check_rewards_writer_that_boosts_good_sibling(tmp_path):
    rng = np.random.default_rng(0)
    bank, deltas = tmp_path / "bank.jsonl", tmp_path / "d.jsonl"
    with bank.open("w") as fb, deltas.open("w") as fd:
        for i in range(40):
            good = i % 4
            sibs = []
            for k in range(4):
                ans = ["Paris" if k == good else "Lyon"] * 8
                sibs.append(Sibling(f"<search>{k}</search>", f"<search>{k}</search>", [float(k == good)] * 4,
                                    outcome_returns=[float(k == good)] * 4, answers=ans))
            q = {"qid": f"q{i}", "question": "q", "ground_truth": {"target": ["Paris"]}, "data_source": "nq" if i % 2 else "hotpotqa"}
            f = Fork(fork_id=f"q{i}@0", qid=f"q{i}", data_source=q["data_source"], turn_index=0, state={"q": q, "turns": []},
                     prompt="p", siblings=sibs)
            fb.write(json.dumps(f.to_dict()) + "\n")
            d = np.zeros(4); d[good] = 1.0
            fd.write(json.dumps({"writer": "good", "fork_id": f.fork_id, "deltas": d.tolist()}) + "\n")
            fd.write(json.dumps({"writer": "base", "fork_id": f.fork_id, "deltas": rng.normal(size=4).tolist()}) + "\n")
    out = subprocess.run([sys.executable, "-m", "chv.scripts.outcome_check", "--bank", str(bank), "--deltas", str(deltas),
                          "--writers", "good", "--baseline", "base", "--B", "300"], capture_output=True, text=True, check=True)
    rep = json.loads(out.stdout)
    assert rep["n_states"] == 40
    for kind in ("f1", "em"):
        assert rep[kind]["selected_return"]["good"] == 1.0 and rep[kind]["selected_return"]["_sibling_mean"] == 0.25
        assert rep[kind]["paired_vs_baseline"]["good"]["ci95"][0] > 0
