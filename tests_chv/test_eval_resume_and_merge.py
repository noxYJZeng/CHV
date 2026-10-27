import json

import pytest

from chv.scripts import eval_full as ef


def _meta(**kw):
    m = {"test_parquet_sha256": "t", "model_sha256": "m", "lora_sha256": None, "eval_code_sha256": "c",
         "retriever": {"e5_Flat.index": {"size": 1}}, "temperature": 0.4, "seed": 1, "seed_stride": 16,
         "n_rows": 3, "limit": None, "model": "/a"}
    m.update(kw)
    return m


def _out(tmp_path, meta, recs):
    out = tmp_path / "out"
    out.mkdir()
    if meta is not None:
        (out / "meta.json").write_text(json.dumps(meta))
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return out


def test_new_directory_has_no_records(tmp_path):
    assert ef.check_resume(tmp_path, _meta(), ["q1"]) == {}


def test_matching_resume_returns_records(tmp_path):
    out = _out(tmp_path, _meta(), [{"qid": "q1"}, {"qid": "q2"}])
    assert set(ef.check_resume(out, _meta(model="/other/path/same/content"), ["q1", "q2", "q3"])) == {"q1", "q2"}


@pytest.mark.parametrize("change", [{"model_sha256": "m2"}, {"test_parquet_sha256": "t2"}, {"temperature": 0.0},
                                    {"eval_code_sha256": "c2"}, {"limit": 3}, {"lora_sha256": "l"},
                                    {"retriever": {}}, {"seed": 2}])
def test_mismatch_is_refused(tmp_path, change):
    out = _out(tmp_path, _meta(), [{"qid": "q1"}])
    with pytest.raises(SystemExit, match="REFUSED"):
        ef.check_resume(out, _meta(**change), ["q1"])


def test_records_without_meta_or_foreign_ids_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="REFUSED"):
        ef.check_resume(_out(tmp_path, None, [{"qid": "q1"}]), _meta(), ["q1"])
    (tmp_path / "x").mkdir()
    out2 = _out(tmp_path / "x", _meta(), [{"qid": "zz"}])
    with pytest.raises(SystemExit, match="REFUSED"):
        ef.check_resume(out2, _meta(), ["q1"])


def test_tree_sha_depends_on_content(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"a")
    h1 = ef.tree_sha256(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"b")
    assert ef.tree_sha256(tmp_path) != h1
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        ef.tree_sha256(tmp_path / "empty")


def test_check_merged():
    torch = pytest.importorskip("torch")
    from chv.scripts.check_merged import compare

    g = torch.Generator().manual_seed(0)
    base = {f"w{i}": torch.randn(16, 16, generator=g) for i in range(4)}
    base["norm"] = torch.ones(16)
    ok = {k: v + 1e-3 * torch.randn(v.shape, generator=g) if k != "norm" else v.clone() for k, v in base.items()}
    assert compare(ok, base)["pass"]
    assert not compare({k: v.clone() for k, v in base.items()}, base)["pass"]             # nothing changed
    swapped = dict(ok, w0=ok["w1"], w1=ok["w0"])
    assert not compare(swapped, base)["pass"]                                              # tensors mixed up
    assert not compare({k: v for k, v in ok.items() if k != "w3"}, base)["pass"]          # missing tensor
    assert not compare(dict(ok, w2=torch.full((16, 16), float("nan"))), base)["pass"]
    assert compare(dict(ok, **{"lm_head.weight": ok["w0"]}), base)["pass"]                # tied head ignored
