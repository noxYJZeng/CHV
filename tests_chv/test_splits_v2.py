from chv.splits_v2 import make_splits_v2, used_qids


def _v1():
    train = [f"nq-{i}" for i in range(100)] + [f"hotpotqa-{i}" for i in range(100)]
    return {"seed": 42, "pools": {"pilot": ["nq-p"], "audit_target": ["hotpotqa-a"], "train": train},
            "pairs": {}}


def test_v2_pools_disjoint_skip_used_and_balanced(tmp_path):
    v1 = _v1()
    src_of = {q: q.split("-")[0] for p in v1["pools"].values() for q in p}
    f = tmp_path / "bank.jsonl"
    f.write_text('{"qid": "nq-3", "x": 1}\n{"q": {"qid": "hotpotqa-7"}}\n')
    used = used_qids([str(f)])
    assert used == {"nq-3", "hotpotqa-7"}
    sizes = {"v2_dev": 10, "v2_confirm": 20}
    v2 = make_splits_v2(v1, src_of, used, sizes=sizes)
    pools = v2["pools"]
    assert pools["pilot"] == ["nq-p"] and pools["audit_target"] == ["hotpotqa-a"]
    for name, n in sizes.items():
        assert len(pools[name]) == n and sum(q.startswith("nq") for q in pools[name]) == n // 2
    new = [q for k in ("v2_dev", "v2_confirm", "train") for q in pools[k]]
    assert len(new) == len(set(new)) == 198 and not used & set(new)
    assert make_splits_v2(v1, src_of, used, sizes=sizes) == v2  # deterministic
