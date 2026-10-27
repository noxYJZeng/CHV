import json

import pytest

pd = pytest.importorskip("pandas")

from chv.scripts import make_train_manifest as mtm


def _df():
    src = ["nq"] * 4 + ["hotpotqa"] * 3
    return pd.DataFrame({"data_source": src,
                         "extra_info": [{"index": i, "question": f"q{i}"} for i in range(7)]})


def test_excluded_rows_match_ids_and_text():
    df = _df()
    pools = {"v2_confirm": ["nq-1", "hotpotqa-5"], "train": ["nq-0"]}
    ex = mtm.excluded_rows(df, pools, ["v2_confirm"], QS)
    assert ex == {"v2_confirm": [1, 5]}


QS = {f"{'nq' if i < 4 else 'hotpotqa'}-{i}": {"question": f"q{i}", "data_source": "nq" if i < 4 else "hotpotqa"}
      for i in range(7)}


@pytest.mark.parametrize("ids,questions", [
    (["hotpotqa-1"], {**QS, "hotpotqa-1": {"question": "q1", "data_source": "hotpotqa"}}),  # row 1 is nq
    (["nq-9"], {**QS, "nq-9": {"question": "q9", "data_source": "nq"}}),                    # row out of range
    (["nq-1"], {**QS, "nq-1": {"question": "other", "data_source": "nq"}}),                 # text differs
    (["nq-1"], {**QS, "nq-1": {"question": "q1", "data_source": "hotpotqa"}}),              # source differs
    (["nq-1"], {k: v for k, v in QS.items() if k != "nq-1"}),                               # not in questions.jsonl
    (["nq-1", "nq-1"], QS)])                                                                # duplicate
def test_mismatches_raise(ids, questions):
    with pytest.raises(ValueError):
        mtm.excluded_rows(_df(), {"p": ids}, ["p"], questions)


def test_unknown_pool_raises():
    with pytest.raises(ValueError):
        mtm.excluded_rows(_df(), {"p": ["nq-1"]}, ["v2_confirm"], QS)


def test_main_writes_parquet_and_manifest(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    df = _df()
    df.to_parquet(tmp_path / "train.parquet")
    (tmp_path / "splits.json").write_text(json.dumps({"pools": {"v2_confirm": ["nq-2", "hotpotqa-6"]}}))
    with open(tmp_path / "questions.jsonl", "w") as f:
        for q, d in QS.items():
            f.write(json.dumps({"qid": q, **d}) + "\n")
    out = tmp_path / "out"
    base = ["x", "--train_parquet", str(tmp_path / "train.parquet"), "--splits", str(tmp_path / "splits.json"),
            "--questions", str(tmp_path / "questions.jsonl"), "--out", str(out)]
    monkeypatch.setattr("sys.argv", base + ["--expect_excluded", "3"])
    with pytest.raises(SystemExit):
        mtm.main()
    monkeypatch.setattr("sys.argv", base + ["--expect_excluded", "2", "--expect_output", "5"])
    mtm.main()
    kept = pd.read_parquet(out / "train.parquet")
    man = json.load(open(out / "manifest.json"))
    assert [e["index"] for e in kept["extra_info"]] == [0, 1, 3, 4, 5]
    assert man["n_input"] == 7 and man["n_output"] == 5 and man["excluded_pools"] == {"v2_confirm": 2}
    assert man["output_sha256"] == mtm.sha256(out / "train.parquet")
