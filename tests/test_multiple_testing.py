"""Holm and Benjamini-Yekutieli adjustments against hand calculations and a loop-based reference."""
import numpy as np
import pytest

from portfolio_engine.regression.multiple_testing import by_adjust, holm_adjust

# Hand example: p = (0.01, 0.04, 0.03, 0.005), m = 4
#   Holm: sorted .005,.01,.03,.04 -> x4,x3,x2,x1 = .02,.03,.06,.04 -> running max .02,.03,.06,.06
#         => adjusted (original order) = .03, .06, .06, .02
#   BY:   c(4) = 1+1/2+1/3+1/4 = 25/12 ; m c = 25/3 ; sorted scaled = p_(i) * (25/3)/i = .041667,.041667,.083333,.083333
#         step-up (running min from the top) unchanged => adjusted = .041667, .083333, .083333, .041667
P = [0.01, 0.04, 0.03, 0.005]


def test_holm_hand_example():
    np.testing.assert_allclose(holm_adjust(P), [0.03, 0.06, 0.06, 0.02], atol=1e-14)


def test_by_hand_example():
    np.testing.assert_allclose(by_adjust(P), [1 / 24, 1 / 12, 1 / 12, 1 / 24], atol=1e-14)


def holm_loop(p):
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    out, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def by_loop(p):
    m = len(p)
    c = sum(1.0 / i for i in range(1, m + 1))
    order = sorted(range(m), key=lambda i: p[i])
    out, run = [0.0] * m, 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        run = min(run, p[i] * m * c / (rank + 1))
        out[i] = min(1.0, run)
    return out


@pytest.mark.parametrize("seed", range(6))
def test_match_loop_references_and_basic_properties(seed):
    rng = np.random.default_rng(seed)
    p = np.round(rng.uniform(0, 1, size=int(rng.integers(2, 40))) ** 2, 6)
    h, b = holm_adjust(p), by_adjust(p)
    np.testing.assert_allclose(h, holm_loop(list(p)), atol=1e-14)
    np.testing.assert_allclose(b, by_loop(list(p)), atol=1e-14)
    for adj in (h, b):
        assert (adj >= p - 1e-15).all() and (adj <= 1).all()                 # never below raw, capped at 1
    order = np.argsort(p, kind="stable")
    assert (np.diff(h[order]) >= -1e-15).all() and (np.diff(b[order]) >= -1e-15).all()   # monotone in p


def test_single_test_unchanged_and_cap():
    assert holm_adjust([0.3]).tolist() == [0.3] and by_adjust([0.3]).tolist() == [0.3]
    assert holm_adjust([0.9, 0.8]).tolist() == [1.0, 1.0]
    assert by_adjust([0.9, 0.8]).max() == 1.0


def test_ties_and_input_not_modified():
    p = np.array([0.02, 0.02, 0.5])
    before = p.copy()
    np.testing.assert_allclose(holm_adjust(p), [0.06, 0.06, 0.5])
    np.testing.assert_array_equal(p, before)


@pytest.mark.parametrize("bad", [[], [0.1, np.nan], [-0.1, 0.5], [0.5, 1.2], [[0.1, 0.2]]])
def test_invalid_inputs_raise(bad):
    for fn in (holm_adjust, by_adjust):
        with pytest.raises(ValueError):
            fn(bad)
