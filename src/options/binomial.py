"""Cox-Ross-Rubinstein binomial tree for European and American options."""
import numpy as np


def crr_price(S, K, T, r, sigma, steps=500, kind="call", american=False, q=0.0):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    j = np.arange(steps + 1)
    ST = S * u ** (steps - j) * d ** j
    values = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)

    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            j = np.arange(n + 1)
            Sn = S * u ** (n - j) * d ** j
            exercise = Sn - K if kind == "call" else K - Sn
            values = np.maximum(values, exercise)
    return float(values[0])
