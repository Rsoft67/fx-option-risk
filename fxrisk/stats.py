"""Tests used to judge a value-at-risk model."""

import numpy as np
from scipy.stats import binom, chi2


def _ll(p: float, hits: int, misses: int) -> float:
    return (hits * np.log(p) if hits else 0.0) + (misses * np.log1p(-p) if misses else 0.0)


def kupiec(hits, p: float) -> float:
    """p-value of: losses exceed the VaR with the announced frequency."""
    h, n = int(np.sum(hits)), len(hits)
    return float(chi2.sf(max(-2 * (_ll(p, h, n - h) - _ll(h / n, h, n - h)), 0), 1))


def christoffersen(hits) -> float:
    """p-value of: an excess today does not make an excess tomorrow more likely."""
    h = np.asarray(hits, dtype=bool)
    a, b = h[:-1], h[1:]
    n00, n01, n10, n11 = (~a & ~b).sum(), (~a & b).sum(), (a & ~b).sum(), (a & b).sum()
    if n01 + n11 == 0 or n10 + n11 == 0:
        return 1.0
    p01, p11, pi = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (len(h) - 1)
    stat = -2 * (_ll(pi, n01 + n11, n00 + n10) - _ll(p01, n01, n00) - _ll(p11, n11, n10))
    return float(chi2.sf(max(stat, 0), 1))


def traffic_light(hits: int, days: int = 250, p: float = 0.01) -> str:
    """Basel zones: yellow from 95% of the binomial distribution, red from 99.99%."""
    c = binom.cdf(hits, days, p)
    return "green" if c < 0.95 else "yellow" if c < 0.9999 else "red"
