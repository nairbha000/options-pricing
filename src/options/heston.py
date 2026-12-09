"""Heston stochastic-volatility call prices (semi-analytic, Albrecher et al. form).

Used to generate a realistic volatility smile: price options under Heston,
then back out Black-Scholes implied volatility at each strike.
"""
import numpy as np
from scipy.integrate import quad


def _char(u, S, T, r, v0, kappa, theta, xi, rho):
    i = 1j
    d = np.sqrt((rho * xi * i * u - kappa) ** 2 + xi**2 * (i * u + u**2))
    g = (kappa - rho * xi * i * u - d) / (kappa - rho * xi * i * u + d)
    C = (r * i * u * T + kappa * theta / xi**2
         * ((kappa - rho * xi * i * u - d) * T - 2 * np.log((1 - g * np.exp(-d * T)) / (1 - g))))
    D = (kappa - rho * xi * i * u - d) / xi**2 * ((1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T)))
    return np.exp(C + D * v0 + i * u * np.log(S))


def call_price(S, K, T, r, v0, kappa, theta, xi, rho):
    i = 1j
    lnK = np.log(K)

    def integrand(u, j):
        if j == 1:
            num = _char(u - i, S, T, r, v0, kappa, theta, xi, rho)
            den = i * u * _char(-i, S, T, r, v0, kappa, theta, xi, rho)
        else:
            num = _char(u, S, T, r, v0, kappa, theta, xi, rho)
            den = i * u
        return np.real(np.exp(-i * u * lnK) * num / den)

    P1 = 0.5 + quad(integrand, 1e-8, 200, args=(1,), limit=400)[0] / np.pi
    P2 = 0.5 + quad(integrand, 1e-8, 200, args=(2,), limit=400)[0] / np.pi
    return S * P1 - K * np.exp(-r * T) * P2
