from chv.scripts.w0_replay import analyze, match, norm, raw_query


def test_raw_query_keeps_text():
    assert raw_query("<search> Foo  Bar</search>") == " Foo  Bar"
    assert raw_query("<answer>x</answer>") is None


def test_match_kinds():
    assert match("Foo Bar", "Foo Bar") == {"raw": True, "norm": True}
    assert match(" foo   bar", "Foo Bar") == {"raw": False, "norm": True}
    assert match("Foo Bar?", "Foo Bar") == {"raw": False, "norm": False}  # punctuation is not normalized
    assert match(None, "Foo") == {"raw": False, "norm": False}
    assert norm(" A\tB ") == "a b"


def _r(qid, t, q, target="q", orig="search"):
    return {"qid": qid, "type": t, "query": q, "target_query": target, "orig_type": orig, "prompt_truncated": False}


def test_analyze_shares():
    recs = [_r("a", "search", "q"), _r("a", "search", "Q"), _r("a", "answer", None, orig="answer"),
            _r("b", "search", "other"), _r("c", "answer", None, target=None)]
    rep = analyze(recs)
    assert rep["replay_search_share"]["share"] == 3 / 5
    assert rep["type_agreement_with_original_same_seed"]["share"] == 4 / 5
    assert rep["match_raw_all_executions"]["share"] == 1 / 4  # c has no target query
    assert rep["match_norm_all_executions"]["share"] == 2 / 4
    assert rep["match_norm_search_executions"]["share"] == 2 / 3
    assert rep["states_without_target_query"] == ["c"]
