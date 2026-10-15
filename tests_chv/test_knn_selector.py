import json
import subprocess
import sys

import numpy as np

from chv.fork import Fork, Sibling
from chv.scripts.knn_selector import embed, knn_score, top_action_return


def test_primitives():
    a, b = embed("who wrote the novel dune"), embed("who wrote the novel emma")
    assert np.isclose(np.linalg.norm(a), 1) and np.allclose(a, embed("Who wrote the novel Dune"))
    assert a @ b > embed("capital city of peru") @ a
    assert knn_score(np.array([1.0, 0.0]), np.array([1.0, 1.0])) == 0.75  # (0.5 + 1) / (1 + 1)
    assert knn_score(np.array([-1.0]), np.array([1.0])) == 0.5  # negative similarity: prior only
    assert top_action_return([0.1, 0.3, 0.3], [0.0, 1.0, 0.5]) == 0.75
    assert top_action_return([0, 0, 0], [0.0, 1.0, 0.5]) == 0.5


def _bank(path, n, rng, words):
    """Questions mention 'alpha' or 'beta'; sibling 0 is the good action. Skill A raises sibling 0 on
    alpha questions (and lowers it on beta ones); skill B the reverse. Returns forks and deltas."""
    forks, deltas = [], []
    for i in range(n):
        kind = words[i % 2]
        R = np.zeros((4, 8)); R[0] = 1.0; R[1:] = rng.integers(0, 2, (3, 8)) * 0.0
        sibs = [Sibling(f"<search>q{k}</search>", f"<search>q{k}</search>", R[k].tolist()) for k in range(4)]
        q = {"qid": f"q{i}", "question": f"question {i} about {kind} topic {kind}", "ground_truth": {"target": ["x"]}, "data_source": "nq"}
        f = Fork(fork_id=f"{path.stem}-{i}@0", qid=f"{path.stem}-{i}", data_source="nq", turn_index=0, state={"q": q, "turns": []},
                 prompt="p", siblings=sibs)
        forks.append(f)
        good = np.array([1.0, 0, 0, 0]) if kind == "alpha" else np.array([-1.0, 0, 0, 0])
        deltas.append({"fork_id": f.fork_id, "lib_id": "A", "deltas": (good + rng.normal(0, .01, 4)).tolist()})
        deltas.append({"fork_id": f.fork_id, "lib_id": "B", "deltas": (-good + rng.normal(0, .01, 4)).tolist()})
    path.write_text("".join(json.dumps(f.to_dict()) + "\n" for f in forks))
    return deltas


def test_analyze_prefers_state_matched_skill(tmp_path):
    rng = np.random.default_rng(0)
    lib = tmp_path / "lib.jsonl"
    lib.write_text("".join(json.dumps({"lib_id": s, "data_source": "nq", "writer": "w", "skill": s}) + "\n" for s in "AB"))
    files = {}
    for name, n in (("train", 40), ("eval", 30)):
        d = _bank(tmp_path / f"{name}.jsonl", n, rng, ["alpha", "beta"])
        (tmp_path / f"{name}_d.jsonl").write_text("".join(json.dumps(x) + "\n" for x in d))
    out = subprocess.run([sys.executable, "-m", "chv.scripts.knn_selector", "analyze", "--library", str(lib),
                          "--train_bank", str(tmp_path / "train.jsonl"), "--train_deltas", str(tmp_path / "train_d.jsonl"),
                          "--eval_bank", str(tmp_path / "eval.jsonl"), "--eval_deltas", str(tmp_path / "eval_d.jsonl"),
                          "--returns", "em", "--B", "200"], capture_output=True, text=True, check=True)
    rep = json.loads(out.stdout)
    assert rep["split"] == "halves" and rep["n_states"] == 30
    assert rep["ha"]["knn_select"] > 0.95 and rep["ha"]["none"] == 0.5
    assert rep["ha_paired"]["knn_select-best_fixed"]["ci95"][0] > 0
    assert rep["act_paired"]["knn_select-none"]["diff"] > 0
