import numpy as np
import pandas as pd

from chv.stage2.evaluation import macro_em, make_test_panels, paired_bootstrap


def test_panels_fixed_and_capped(tmp_path):
    rows = [{"data_source": s, "extra_info": {"index": i, "question": f"{s}{i}"},
             "reward_model": {"ground_truth": {"target": np.array(["x"])}}}
            for s, n in (("nq", 50), ("bamboogle", 7)) for i in range(n)]
    p = tmp_path / "test.parquet"
    pd.DataFrame(rows).to_parquet(p)
    a, b = make_test_panels(str(p), per_source=10), make_test_panels(str(p), per_source=10)
    assert a == b and len(a["nq"]) == 10 and len(a["bamboogle"]) == 7


def test_macro_em_and_bootstrap():
    rng = np.random.default_rng(0)
    a = {s: {f"q{i}": float(rng.random() < 0.5) for i in range(400)} for s in ("nq", "hotpotqa")}
    assert abs(macro_em(a) - 50) < 5
    same = paired_bootstrap(a, a, B=300)
    assert same["diff"] == 0 and same["verdict"] == "practical_equivalence"
    better = {s: {q: 1.0 for q in v} for s, v in a.items()}
    assert paired_bootstrap(better, a, B=300)["verdict"] == "a_better"
