"""The BG/NBD and Gamma-Gamma implementations are checked against data simulated from the
models themselves: if the maths is right, fitting recovers the generating parameters and
the forecasts match the simulated future."""

import numpy as np
import pytest

from cohort_cltv.models import BGNBD, GammaGamma

TRUE = dict(r=0.5, alpha=8.0, a=0.9, b=2.5)


@pytest.fixture(scope="module")
def simulated():
    rng = np.random.default_rng(11)
    n = 30_000
    T = rng.uniform(40, 100, n)
    x, tx, T, future = BGNBD.simulate(n, T, **TRUE, holdout=12, rng=rng)
    return x, tx, T, future


def test_bgnbd_recovers_parameters(simulated):
    x, tx, T, _ = simulated
    m = BGNBD().fit(x, tx, T)
    assert m.converged_
    for name, true in TRUE.items():
        assert m.params_[name] == pytest.approx(true, rel=0.15), name
    # the fitted optimum must be at least as good as the generating parameters
    nll_true = BGNBD._neg_log_likelihood(np.log(list(TRUE.values())), x, tx, T, 0.0)
    assert m.nll_ <= nll_true + 1e-6


def test_bgnbd_forecasts_match_simulated_future(simulated):
    x, tx, T, future = simulated
    m = BGNBD().fit(x, tx, T)
    pred = m.expected_purchases(12, x, tx, T)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    assert pred.sum() == pytest.approx(future.sum(), rel=0.05)
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 99)]:
        k = (x >= lo) & (x <= hi)
        assert pred[k].mean() == pytest.approx(future[k].mean(), rel=0.12), (lo, hi)


def test_bgnbd_prediction_properties(simulated):
    x, tx, T, _ = simulated
    m = BGNBD().fit(x[:5000], tx[:5000], T[:5000])
    p_alive = m.prob_alive(x, tx, T)
    assert ((p_alive >= 0) & (p_alive <= 1)).all()
    assert (p_alive[x == 0] == 1.0).all()  # documented model property
    e4, e12 = (m.expected_purchases(t, x, tx, T) for t in (4, 12))
    assert (e12 >= e4 - 1e-12).all()  # more time -> more expected purchases
    # more repeat purchases (same recency/age) -> higher expected future purchases
    lo, hi = (m.expected_purchases(12, np.array([k]), np.array([20.0]), np.array([30.0]))[0] for k in (1, 6))
    assert hi > lo


def test_bgnbd_rejects_inconsistent_summary_data():
    with pytest.raises(ValueError):
        BGNBD().fit([1.0, 0.0], [5.0, 3.0], [4.0, 10.0])  # recency > T, and recency > 0 with frequency 0


def test_gamma_gamma_recovers_parameters_and_shrinks():
    rng = np.random.default_rng(5)
    n, p, q, v = 20_000, 2.0, 3.0, 90.0
    x = rng.integers(1, 8, n).astype(float)
    nu = rng.gamma(q, 1.0 / v, n)  # per-customer rate
    m = rng.gamma(p * x, 1.0 / (x * nu))  # mean of x gamma(p, nu) transaction values
    g = GammaGamma().fit(x, m)
    assert g.converged_
    assert g.params_["p"] == pytest.approx(p, rel=0.1)
    assert g.params_["q"] == pytest.approx(q, rel=0.1)
    assert g.params_["v"] == pytest.approx(v, rel=0.1)
    pop_mean = g.params_["p"] * g.params_["v"] / (g.params_["q"] - 1)
    one, many = g.expected_value(1, 500.0), g.expected_value(50, 500.0)
    # a customer's own mean counts for more the more transactions we have seen
    assert abs(many - 500) < abs(one - 500)
    assert pop_mean < one < 500
