import numpy as np
import pytest

from chv.fork import Fork, Sibling
from chv.returns import f1_score, returns_matrix


def test_f1_matches_standard_definition():
    assert f1_score("Marc Forster", ["Marc Forster"]) == 1.0
    assert f1_score("the Marc Forster", ["marc forster."]) == 1.0  # same normalization as EM
    assert f1_score("Forster", ["Marc Forster"]) == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert f1_score("", ["x"]) == 0.0 and f1_score("Paris", ["Lyon", "Paris"]) == 1.0


def test_returns_matrix_em_and_f1():
    sibs = [Sibling("r", "a", returns=[1.0, 0.0], answers=["Paris", "Paris France"]),
            Sibling("r", "a", returns=[0.0, 0.0], answers=["", "Lyon"])]
    f = Fork("q@0", "q", "nq", 0, {"q": {"ground_truth": {"target": ["Paris"]}}}, "p", sibs)
    assert np.array_equal(returns_matrix(f, "em"), [[1, 0], [0, 0]])
    assert np.allclose(returns_matrix(f, "f1"), [[1.0, 2 / 3], [0.0, 0.0]])
    old = Fork("q@0", "q", "nq", 0, {"q": {"ground_truth": {"target": ["Paris"]}}}, "p",
               [Sibling("r", "a", returns=[1.0])])
    with pytest.raises(ValueError):
        returns_matrix(old, "f1")
