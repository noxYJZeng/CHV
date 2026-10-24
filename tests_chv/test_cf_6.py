import numpy as np

from chv.cf_6_analysis import POP, analyze6, contrast, reading, routers, values


def _data(dc_exec_shift=0.0):
    """Answer states: answering is worth 1, searching 0; search and near-tie states the reverse."""
    strata = {f"a{i}": "answer" for i in range(10)}
    strata.update({f"s{i}": "search" for i in range(10)})
    strata.update({f"t{i}": "near_tie" for i in range(10)})
    rows = []
    for e in ("grpo", "dc", "df"):
        for q, k in strata.items():
            va, vs = (1.0, 0.0) if k == "answer" else (0.0, 1.0)
            if e == "dc":
                va, vs = va + dc_exec_shift, vs + dc_exec_shift
            rows.append({"executor": e, "qid": q, "V_answer": va, "V_search": vs, "EM_answer": va, "EM_search": vs})
    probs = {"grpo": {q: 0.0 for q in strata},
             "dc": {q: (0.8 if k == "answer" else 0.0) for q, k in strata.items()},
             "df": {q: 0.0 for q in strata}}
    return rows, probs, strata


def test_route_value_weighting():
    rows, probs, strata = _data()
    V, P = values(rows), routers(probs, strata)
    c = contrast(V, P, strata, ("grpo", "dc"), ("grpo", "df"), n_boot=200)
    assert np.isclose(c["answer"]["diff"], 0.8) and np.isclose(c["search"]["diff"], 0.0)
    assert np.isclose(c["weighted"]["diff"], 0.8 * POP["answer"] / sum(POP.values()))
    lab = contrast(V, P, strata, ("grpo", "label"), ("grpo", "always_search"), n_boot=200)
    assert np.isclose(lab["answer"]["diff"], 1.0)


def test_reading_damage_vs_selection():
    rows, probs, strata = _data(dc_exec_shift=-0.3)
    rep = analyze6(rows, probs, strata, n_boot=200)
    assert rep["decision"]["ROUTE"] == "positive" and rep["decision"]["EXEC"] == "damaged"
    probs["dc"] = {q: (0.0 if k == "answer" else 0.5) for q, k in strata.items()}  # answers the wrong states
    rep = analyze6(rows, probs, strata, n_boot=200)
    assert rep["decision"]["ROUTE"] == "not_positive"


def test_reading_labels():
    r = lambda d, lo, hi: {"weighted": {"diff": d, "ci95": [lo, hi]}}
    assert reading(r(0.1, -0.01, 0.2), r(0.0, -0.1, 0.1))["ROUTE"] == "unclear"
    assert reading(r(0.1, -0.01, 0.2), r(0.0, -0.1, 0.1))["EXEC"] == "not_damaged"
    assert reading(r(0.1, 0.01, 0.2), r(-0.01, -0.1, 0.1))["EXEC"] == "unclear"


def test_nonfinite_state_dropped_for_all():
    rows, probs, strata = _data()
    rows[0]["V_answer"] = float("nan")  # grpo, a0
    V, P = values(rows), routers(probs, strata)
    c = contrast(V, P, strata, ("dc", "dc"), ("df", "dc"), n_boot=50)
    assert c["answer"]["n"] == 9
