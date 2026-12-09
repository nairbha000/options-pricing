"""Delta-hedging simulation: sell a call, hedge with stock, measure the P&L."""
import numpy as np

from . import bs


def simulate_paths(S0, T, mu, sigma, steps, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / steps
    z = rng.standard_normal((n_paths, steps))
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(np.cumsum(log_ret, axis=1))
    return paths


def delta_hedge_pnl(paths, K, T, r, sigma_hedge, premium, cost_bps=0.0):
    """P&L of a short call that is delta-hedged at every step of `paths`.

    sigma_hedge: volatility used to compute the hedge ratio.
    premium: price received for the call at time 0.
    cost_bps: transaction cost per share traded, in basis points of price.
    Returns P&L per path (positive = hedger made money).
    """
    n_paths, n = paths.shape
    steps = n - 1
    dt = T / steps
    cost = cost_bps / 1e4

    S = paths[:, 0]
    delta = bs.greeks(S, K, T, r, sigma_hedge)["delta"]
    cash = premium - delta * S - cost * np.abs(delta) * S

    for t in range(1, steps):
        S = paths[:, t]
        tau = T - t * dt
        new_delta = bs.greeks(S, K, tau, r, sigma_hedge)["delta"]
        trade = new_delta - delta
        cash = cash * np.exp(r * dt) - trade * S - cost * np.abs(trade) * S
        delta = new_delta

    S_T = paths[:, -1]
    cash = cash * np.exp(r * dt)
    payoff = np.maximum(S_T - K, 0)
    return cash + delta * S_T - cost * np.abs(delta) * S_T - payoff
