from chv.fork import Fork, Sibling
from chv.scripts.control_skills import control_skills


def _fork(i, best):
    sibs = [Sibling(response=f"<search>q{k}</search>", action=f"<search>q{k}</search>",
                    returns=[1.0 if k == best else 0.0] * 4, answers=["Paris" if k == best else "Lyon"] * 4)
            for k in range(4)]
    return Fork(fork_id=f"q{i}@0", qid=f"q{i}", data_source="nq", turn_index=0,
                state={"q": {"ground_truth": {"target": [f"Paris{i}", "Paris"]}}}, prompt="p", siblings=sibs)


def test_control_skills():
    forks = [_fork(i, best=i % 4) for i in range(5)]
    out = control_skills(forks, "f1")
    assert set(out) == {"ctrl_answer", "ctrl_best", "ctrl_worst", "ctrl_shuffled"}
    for i, f in enumerate(forks):
        assert out["ctrl_best"][i]["skill"] == f"Next, search for exactly: q{i % 4}"
        assert out["ctrl_worst"][i]["skill"] != out["ctrl_best"][i]["skill"]
        assert out["ctrl_answer"][i]["skill"] == f"The correct final answer is: Paris{i}."
        assert out["ctrl_shuffled"][i]["skill"] != out["ctrl_answer"][i]["skill"]
    assert sorted(r["skill"] for r in out["ctrl_shuffled"]) == sorted(r["skill"] for r in out["ctrl_answer"])
