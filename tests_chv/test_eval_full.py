import numpy as np
import pandas as pd
import pytest

from chv.scripts.eval_full import question_rows, summarize


def _parquet(tmp_path, sizes):
    rows = [{"data_source": s, "extra_info": {"index": k, "question": f"{s}{i}"},
             "reward_model": {"ground_truth": {"target": np.array(["x"])}}}
            for k, (s, i) in enumerate((s, i) for s, n in sizes for i in range(n))]
    p = tmp_path / "test.parquet"
    pd.DataFrame(rows).to_parquet(p)
    return str(p)


def test_question_rows_take_every_record(tmp_path):
    rows = question_rows(_parquet(tmp_path, (("nq", 1500), ("bamboogle", 7))))
    assert len(rows) == 1507 and len({r["qid"] for r in rows}) == 1507  # no 1000-per-set cap


def test_summarize_requires_every_record_and_macro_averages(tmp_path):
    rows = question_rows(_parquet(tmp_path, (("nq", 4), ("bamboogle", 2))))
    recs = {r["qid"]: {"em": 1.0 if r["data_source"] == "nq" else 0.0, "f1": 0.5, "turns": 2, "n_search": 1}
            for r in rows}
    rep = summarize(rows, recs)
    assert rep["macro_em"] == 50.0 and rep["n"] == {"nq": 4, "bamboogle": 2} and rep["search_count_share"][1] == 1.0
    del recs[rows[0]["qid"]]
    with pytest.raises(ValueError):
        summarize(rows, recs)
