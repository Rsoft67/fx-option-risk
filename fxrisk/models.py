"""Four ways to describe tomorrow's returns. All of them only use returns up to today."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

LAMBDA = 0.94  # RiskMetrics value for daily data, not tuned here
WINDOW = 500


def ewma_covariances(r: np.ndarray, lam: float = LAMBDA, start: int = 60) -> np.ndarray:
    """covs[t] is the covariance known at the end of day t-1: it does not contain r[t]."""
    covs = np.full((len(r) + 1, r.shape[1], r.shape[1]), np.nan)
    c = r[:start].T @ r[:start] / start
    covs[start] = c
    for t in range(start, len(r)):
        c = lam * c + (1 - lam) * np.outer(r[t], r[t])
        covs[t + 1] = c
    return covs


def fit_df(r: np.ndarray, covs: np.ndarray) -> float:
    """Degrees of freedom of a multivariate Student-t, by maximum likelihood on past days."""
    m = r.shape[1]
    q = np.einsum("ti,ti->t", r, np.linalg.solve(covs, r[:, :, None])[:, :, 0])

    def loss(nu):
        return -np.mean(gammaln((nu + m) / 2) - gammaln(nu / 2) - m / 2 * np.log(nu - 2)
                        - (nu + m) / 2 * np.log1p(q / (nu - 2)))

    return float(minimize_scalar(loss, bounds=(2.1, 60), method="bounded").x)


def rescaled_history(r: np.ndarray, covs: np.ndarray, t: int, window: int = WINDOW) -> np.ndarray:
    """Past returns, each divided by the volatility of its day and multiplied by today's volatility."""
    vol = np.sqrt(np.diagonal(covs, axis1=1, axis2=2))
    return r[t - window:t] / vol[t - window:t] * vol[t]
