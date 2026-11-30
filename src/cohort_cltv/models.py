"""Probabilistic CLTV models, implemented from the original papers.

* **BG/NBD** - Fader, Hardie & Lee (2005), "Counting Your Customers the Easy Way".
  Predicts *how many purchases* each customer will make. Each customer buys at their own
  Poisson rate ``lambda ~ Gamma(r, alpha)`` and after every *repeat* purchase may become
  inactive with probability ``p ~ Beta(a, b)`` (the initial purchase cannot trigger
  dropout, which is why a customer with no repeat purchase has P(alive) = 1).
* **Gamma-Gamma** - Fader & Hardie (2013), "The Gamma-Gamma Model of Monetary Value".
  Predicts the *average value of a purchase*, shrinking each customer's observed mean
  toward the population mean (more shrinkage for customers with few purchases).

Time is measured in **weeks**. ``frequency`` is the number of *repeat* transactions,
``recency`` the age (weeks) of the customer at their last transaction, and ``T`` the age
at the end of the observation period.

The implementation is deliberately dependency-light (numpy + scipy) so it runs on any
recent Python; ``tests/test_models.py`` checks parameter recovery and forecast accuracy
against data simulated from the model itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1, logsumexp


def _as_arrays(*cols):
    return [np.asarray(c, dtype=float) for c in cols]


@dataclass
class BGNBD:
    """Beta-Geometric / Negative-Binomial-Distribution model."""

    penalizer: float = 0.0
    params_: dict = field(default_factory=dict)
    converged_: bool = False
    nll_: float = np.nan

    # --- fitting ------------------------------------------------------------------
    @staticmethod
    def _neg_log_likelihood(log_params, x, t_x, T, penalizer):
        r, alpha, a, b = np.exp(log_params)
        a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        a3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            a4 = np.log(a) - np.log(b + np.maximum(x, 1) - 1) - (r + x) * np.log(alpha + t_x)
        a4 = np.where(x > 0, a4, -np.inf)
        ll = a1 + a2 + logsumexp(np.vstack([a3, a4]), axis=0)
        penalty = penalizer * np.sum(np.exp(log_params) ** 2)
        return -np.mean(ll) + penalty

    def fit(self, frequency, recency, T, start=(1.0, 10.0, 1.0, 2.0)) -> "BGNBD":
        x, t_x, T = _as_arrays(frequency, recency, T)
        if np.any(t_x > T + 1e-9) or np.any(x < 0) or np.any((x == 0) & (t_x > 1e-9)):
            raise ValueError("Inconsistent summary data: need 0 <= recency <= T and recency == 0 when frequency == 0.")
        best = None
        for scale in (1.0, 0.3, 3.0):  # a few starts guards against a poor local optimum
            x0 = np.log(np.asarray(start) * np.array([1, scale, 1, 1]))
            res = minimize(
                self._neg_log_likelihood,
                x0,
                args=(x, t_x, T, self.penalizer),
                method="L-BFGS-B",
                bounds=[(-8, 8)] * 4,
            )
            if best is None or res.fun < best.fun:
                best = res
        self.converged_ = bool(best.success)
        self.nll_ = float(best.fun)
        self.params_ = dict(zip(("r", "alpha", "a", "b"), np.exp(best.x)))
        return self

    # --- predictions --------------------------------------------------------------
    def _p(self):
        if not self.params_:
            raise RuntimeError("Model is not fitted.")
        p = self.params_
        return p["r"], p["alpha"], p["a"], p["b"]

    def prob_alive(self, frequency, recency, T):
        """P(customer is still 'alive' at T | history). Customers with x = 0 get 1.0 (a known model property)."""
        r, alpha, a, b = self._p()
        x, t_x, T = _as_arrays(frequency, recency, T)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (a / (b + np.maximum(x, 1) - 1)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
        return np.where(x > 0, 1.0 / (1.0 + ratio), 1.0)

    def expected_purchases(self, t, frequency, recency, T):
        """E[# purchases in the next ``t`` weeks | history] (Fader, Hardie & Lee 2005, eq. 10)."""
        r, alpha, a, b = self._p()
        if abs(a - 1.0) < 1e-6:  # the closed form is 0/0 exactly at a = 1
            a = 1.0 + 1e-6
        x, t_x, T = _as_arrays(frequency, recency, T)
        t = np.asarray(t, dtype=float)
        z = t / (alpha + T + t)
        hyp = hyp2f1(r + x, b + x, a + b + x - 1.0, z)
        first = (a + b + x - 1.0) / (a - 1.0)
        second = 1.0 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = 1.0 + np.where(
                x > 0, (a / (b + np.maximum(x, 1) - 1)) * ((alpha + T) / (alpha + t_x)) ** (r + x), 0.0
            )
        return first * second / denom

    # --- simulation (used by the tests) -------------------------------------------
    @staticmethod
    def simulate(n, T, r, alpha, a, b, holdout=0.0, rng=None):
        """Simulate ``n`` customers observed for ``T`` weeks, plus a ``holdout`` period.

        Returns ``(frequency, recency, T, future_purchases)`` where the first three are
        the model inputs (repeat purchases made within ``T``) and ``future_purchases``
        counts purchases made in the following ``holdout`` weeks.
        """
        rng = np.random.default_rng(rng)
        T = np.broadcast_to(np.asarray(T, dtype=float), (n,)).copy()
        lam = rng.gamma(r, 1.0 / alpha, n)
        p = rng.beta(a, b, n)
        freq = np.zeros(n)
        rec = np.zeros(n)
        future = np.zeros(n)
        for i in range(n):
            t = 0.0  # the initial purchase happens at t = 0 and cannot trigger dropout
            while True:
                t += rng.exponential(1.0 / lam[i])
                if t > T[i] + holdout:
                    break
                if t <= T[i]:
                    freq[i] += 1
                    rec[i] = t
                else:
                    future[i] += 1
                if rng.random() < p[i]:  # may become inactive after any repeat purchase
                    break
        return freq, rec, T, future


@dataclass
class GammaGamma:
    """Gamma-Gamma model of average transaction value (Fader & Hardie 2013).

    ``fit(frequency, mean_value)`` takes, per customer, the number of transactions
    ``x >= 1`` and the mean value ``m`` of those transactions.
    """

    penalizer: float = 0.0
    params_: dict = field(default_factory=dict)
    converged_: bool = False

    @staticmethod
    def _neg_log_likelihood(log_params, x, m, penalizer):
        p, q, v = np.exp(log_params)
        ll = (
            gammaln(p * x + q)
            - gammaln(p * x)
            - gammaln(q)
            + q * np.log(v)
            + (p * x - 1.0) * np.log(m)
            + p * x * np.log(x)
            - (p * x + q) * np.log(x * m + v)
        )
        return -np.mean(ll) + penalizer * np.sum(np.exp(log_params) ** 2)

    def fit(self, frequency, mean_value, start=(2.0, 3.0, 100.0)) -> "GammaGamma":
        x, m = _as_arrays(frequency, mean_value)
        keep = (x >= 1) & (m > 0)
        x, m = x[keep], m[keep]
        res = minimize(
            self._neg_log_likelihood,
            np.log(start),
            args=(x, m, self.penalizer),
            method="L-BFGS-B",
            bounds=[(-8, 10)] * 3,
        )
        self.converged_ = bool(res.success)
        self.params_ = dict(zip(("p", "q", "v"), np.exp(res.x)))
        return self

    def expected_value(self, frequency, mean_value):
        """E[value of a customer's next transaction | their history].

        A weighted average of the population mean ``p*v/(q-1)`` and the customer's own
        mean; the weight on the customer's own mean grows with the number of
        transactions ``x``.
        """
        if not self.params_:
            raise RuntimeError("Model is not fitted.")
        p, q, v = self.params_["p"], self.params_["q"], self.params_["v"]
        x, m = _as_arrays(frequency, mean_value)
        if q <= 1:
            raise ValueError("Gamma-Gamma fit has q <= 1, so the population mean is undefined.")
        return (q - 1) / (p * x + q - 1) * (p * v / (q - 1)) + (p * x) / (p * x + q - 1) * m
