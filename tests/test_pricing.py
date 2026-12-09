import numpy as np
import pytest

from src.options import binomial, bs, hedge, heston

S, K, T, r, SIG = 100.0, 100.0, 0.25, 0.04, 0.20


def test_known_black_scholes_value():
    # Hull's textbook example: S=42, K=40, T=0.5, r=10%, sigma=20% -> call 4.76
    assert bs.price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.7594, abs=1e-3)


def test_put_call_parity():
    c, p = bs.price(S, K, T, r, SIG), bs.price(S, K, T, r, SIG, "put")
    assert c - p == pytest.approx(S - K * np.exp(-r * T), abs=1e-10)


def test_binomial_converges_to_black_scholes():
    assert binomial.crr_price(S, K, T, r, SIG, 2000) == pytest.approx(bs.price(S, K, T, r, SIG), abs=2e-3)


def test_american_put_worth_at_least_european():
    am = binomial.crr_price(S, K, T, r, SIG, 500, "put", american=True)
    eu = binomial.crr_price(S, K, T, r, SIG, 500, "put")
    assert am >= eu


def test_delta_matches_finite_difference():
    h = 1e-4
    fd = (bs.price(S + h, K, T, r, SIG) - bs.price(S - h, K, T, r, SIG)) / (2 * h)
    assert bs.greeks(S, K, T, r, SIG)["delta"] == pytest.approx(fd, rel=1e-6)


@pytest.mark.parametrize("vol", [0.05, 0.2, 0.6, 1.5])
def test_implied_vol_round_trip(vol):
    p = bs.price(S, 110, T, r, vol)
    assert bs.implied_vol(p, S, 110, T, r) == pytest.approx(vol, abs=1e-6)


def test_heston_with_no_vol_of_vol_matches_black_scholes():
    c = heston.call_price(S, K, T, r, v0=0.04, kappa=2.0, theta=0.04, xi=1e-3, rho=0.0)
    assert c == pytest.approx(bs.price(S, K, T, r, 0.20), abs=1e-3)


def test_daily_hedge_pnl_is_centered_near_zero():
    paths = hedge.simulate_paths(S, T, 0.08, SIG, 63, 5000, seed=7)
    pnl = hedge.delta_hedge_pnl(paths, K, T, r, SIG, bs.price(S, K, T, r, SIG))
    assert abs(pnl.mean()) < 0.05
