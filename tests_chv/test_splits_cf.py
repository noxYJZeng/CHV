import random

from chv.splits_cf import make_cf_splits, make_confirm_panels, stage2_drawn


def test_stage2_drawn_matches_trainer_sampling_rule():
    pool = [f"q{i}" for i in range(500)]
    got = stage2_drawn(pool, seeds=(17,), updates=2, per_update=5)
    want = set()
    for u in range(2):  # Stage2Trainer.collect: random.Random(seed * 1_000_003 + u).sample(questions, 64)
        want.update(random.Random(17 * 1_000_003 + u).sample(pool, 5))
    assert got == want


def test_cf_dev_excludes_drawn_and_leaves_train():
    train = [f"nq-{i}" for i in range(50)] + [f"hotpotqa-{i}" for i in range(50)]
    src = {q: q.split("-")[0] for q in train}
    v2 = {"seed": 2026, "pools": {"train": train, "v2_dev": ["x"]}}
    drawn = {f"nq-{i}" for i in range(10)}
    cf = make_cf_splits(v2, src, drawn, per_source=20)
    dev = cf["pools"]["cf_actor_dev"]
    assert len(dev) == 40 and not set(dev) & drawn
    assert sum(q.startswith("nq") for q in dev) == 20
    assert not set(dev) & set(cf["pools"]["train"]) and len(cf["pools"]["train"]) == 60
    assert cf["pools"]["v2_dev"] == ["x"] and cf == make_cf_splits(v2, src, drawn, per_source=20)


def test_confirm_panels_use_only_unused_questions():
    rows = {"nq": [{"qid": f"nq-{i}"} for i in range(10)], "bamboogle": [{"qid": "b-0"}]}
    out = make_confirm_panels(rows, {"nq-0", "nq-1", "b-0"}, per_source=5)
    assert "bamboogle" not in out and len(out["nq"]) == 5
    assert not {r["qid"] for r in out["nq"]} & {"nq-0", "nq-1"}


def test_l0_confirm_pool_from_train_only():
    from chv.splits_cf import make_l0_confirm
    train = [f"nq-{i}" for i in range(40)] + [f"hotpotqa-{i}" for i in range(40)]
    src = {q: q.split("-")[0] for q in train}
    cf = {"pools": {"train": train, "cf_actor_dev": ["nq-x"]}}
    drawn = {f"hotpotqa-{i}" for i in range(5)}
    out = make_l0_confirm(cf, src, drawn, per_source=10)
    pool = out["pools"]["cf_l0_confirm"]
    assert len(pool) == 20 and not set(pool) & drawn and not set(pool) & set(out["pools"]["train"])
    assert len(out["pools"]["train"]) == 60 and out["pools"]["cf_actor_dev"] == ["nq-x"]
    assert out == make_l0_confirm(cf, src, drawn, per_source=10)
