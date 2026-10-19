from chv.scripts.actor_analysis import compare


def _run(vals):
    return {"per_question": {"x": {f"q{i}": v for i, v in enumerate(vals)}},
            "per_question_f1": {"x": {f"q{i}": v for i, v in enumerate(vals)}}}


def test_compare_seed_mean_and_verdict():
    a = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1] * 20
    b = [0, 1, 0, 0, 0, 1, 0, 0, 1, 0] * 20
    runs = {("a", s): _run(a) for s in (1, 2, 3)} | {("b", s): _run(b) for s in (1, 2, 3)}
    out = compare(runs, "a", "b", "em", seeds=(1, 2, 3), n_boot=500)
    assert abs(out["diff"] - 40.0) < 1e-9
    assert out["per_seed"] == {"1": 40.0, "2": 40.0, "3": 40.0}
    assert out["verdict"] == "difference"
    same = compare(runs, "a", "a", "em", seeds=(1, 2, 3), n_boot=500)
    assert same["diff"] == 0 and same["verdict"] == "practical_equivalence"
