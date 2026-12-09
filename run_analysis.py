"""Run every experiment, save charts to charts/ and numbers to output/results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.options import binomial, bs, hedge, heston

ROOT = Path(__file__).parent
(ROOT / "charts").mkdir(exist_ok=True)
(ROOT / "output").mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, ORANGE, GRAY = "#2B6CB0", "#DD6B20", "#718096"
R = {}

# Base contract: 3-month at-the-money call
S0, K, T, r, sigma = 100.0, 100.0, 0.25, 0.04, 0.20
bs_call = float(bs.price(S0, K, T, r, sigma))
bs_put = float(bs.price(S0, K, T, r, sigma, "put"))
R["base"] = {"S": S0, "K": K, "T": T, "r": r, "sigma": sigma,
             "call": round(bs_call, 4), "put": round(bs_put, 4),
             "parity_error": abs(bs_call - bs_put - (S0 - K * np.exp(-r * T)))}

# 1. Binomial tree converges to Black-Scholes
steps_list = [10, 25, 50, 100, 250, 500, 1000, 2000]
errs = [abs(binomial.crr_price(S0, K, T, r, sigma, n) - bs_call) for n in steps_list]
R["binomial"] = {"steps": steps_list, "abs_error": [round(e, 6) for e in errs]}
am_put = binomial.crr_price(S0, K, T, r, sigma, 2000, "put", american=True)
eu_put = binomial.crr_price(S0, K, T, r, sigma, 2000, "put")
R["american_put"] = {"american": round(am_put, 4), "european": round(eu_put, 4),
                     "early_exercise_premium": round(am_put - eu_put, 4)}

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.loglog(steps_list, errs, "o-", color=BLUE)
ax.set_xlabel("Tree steps")
ax.set_ylabel("|Binomial price − Black-Scholes| ($)")
ax.set_title("Binomial tree converges to Black-Scholes (error ≈ 1/steps)")
fig.tight_layout(); fig.savefig(ROOT / "charts/binomial_convergence.png"); plt.close(fig)

# 2. Analytic Greeks vs finite differences
g = bs.greeks(S0, K, T, r, sigma)
h = 1e-4
fd = {
    "delta": (bs.price(S0 + h, K, T, r, sigma) - bs.price(S0 - h, K, T, r, sigma)) / (2 * h),
    "gamma": (bs.price(S0 + h, K, T, r, sigma) - 2 * bs_call + bs.price(S0 - h, K, T, r, sigma)) / h**2,
    "vega": (bs.price(S0, K, T, r, sigma + h) - bs.price(S0, K, T, r, sigma - h)) / (2 * h),
    "theta": -(bs.price(S0, K, T + h, r, sigma) - bs.price(S0, K, T - h, r, sigma)) / (2 * h),
}
R["greeks"] = {k: {"analytic": round(float(g[k]), 6), "finite_diff": round(float(fd[k]), 6)} for k in fd}
R["greeks_max_rel_error"] = max(abs(g[k] - fd[k]) / abs(g[k]) for k in fd)

# 3. Volatility smile from a Heston model
hp = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.7)
Th = 0.5
strikes = np.arange(70, 131, 5.0)
ivs = []
for k_ in strikes:
    c = heston.call_price(S0, k_, Th, r, **hp)
    ivs.append(bs.implied_vol(c, S0, k_, Th, r))
ivs = np.array(ivs)
R["smile"] = {"model": "Heston", "params": hp, "T": Th,
              "strikes": strikes.tolist(), "implied_vol": [round(float(v), 4) for v in ivs]}
iv = dict(zip(strikes, ivs))
R["smile_summary"] = {"iv_80": round(float(iv[80.0]), 4), "iv_100": round(float(iv[100.0]), 4),
                      "iv_120": round(float(iv[120.0]), 4),
                      "skew_80_minus_120_vol_pts": round(float((iv[80.0] - iv[120.0]) * 100), 2)}

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(strikes, ivs * 100, "o-", color=BLUE, label="Heston-implied vol")
ax.axhline(20, color=GRAY, ls="--", lw=1, label="Flat 20% (Black-Scholes assumption)")
ax.set_xlabel("Strike (spot = 100)")
ax.set_ylabel("Implied volatility (%)")
ax.set_title("Negative spot-vol correlation creates a downside skew")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(ROOT / "charts/volatility_smile.png"); plt.close(fig)

# 4. Hedging error vs rebalancing frequency (realized vol = implied vol)
N = 20_000
mu = 0.08
freq = {"Monthly (3)": 3, "Weekly (13)": 13, "Daily (63)": 63, "4x daily (252)": 252}
freq_rows = []
for label, steps in freq.items():
    paths = hedge.simulate_paths(S0, T, mu, sigma, steps, N, seed=1)
    pnl = hedge.delta_hedge_pnl(paths, K, T, r, sigma, bs_call)
    freq_rows.append({"rebalance": label, "steps": steps, "mean": round(float(pnl.mean()), 4),
                      "std": round(float(pnl.std()), 4),
                      "std_pct_premium": round(float(pnl.std() / bs_call * 100), 2)})
R["hedge_frequency"] = freq_rows

fig, ax = plt.subplots(figsize=(6, 3.6))
xs = [row["steps"] for row in freq_rows]
ys = [row["std_pct_premium"] for row in freq_rows]
ax.loglog(xs, ys, "o-", color=BLUE, label="Simulated")
ref = ys[0] * np.sqrt(xs[0] / np.array(xs))
ax.loglog(xs, ref, "--", color=GRAY, label="1/√(rebalances) reference")
for x, y in zip(xs, ys):
    ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(5, 6), fontsize=9)
from matplotlib.ticker import ScalarFormatter, NullFormatter
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(ScalarFormatter()); axis.set_minor_formatter(NullFormatter())
ax.set_yticks([5, 10, 20, 40]); ax.set_xticks(xs)
ax.set_xlabel("Hedge rebalances over 3 months")
ax.set_ylabel("Std of hedged P&L (% of premium)")
ax.set_title("Hedging error shrinks with the square root of rebalances")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(ROOT / "charts/hedge_error_vs_frequency.png"); plt.close(fig)

# 5. Selling at the wrong volatility: implied 20%, realized 15% / 20% / 25%
mis_rows = []
fig, ax = plt.subplots(figsize=(6, 3.6))
for real_vol, color in [(0.15, BLUE), (0.20, GRAY), (0.25, ORANGE)]:
    paths = hedge.simulate_paths(S0, T, mu, real_vol, 63, N, seed=2)
    pnl = hedge.delta_hedge_pnl(paths, K, T, r, sigma, bs_call)
    ref_pnl = bs_call - float(bs.price(S0, K, T, r, real_vol))
    mis_rows.append({"realized_vol": real_vol, "mean_pnl": round(float(pnl.mean()), 4),
                     "std_pnl": round(float(pnl.std()), 4),
                     "price_gap_reference": round(ref_pnl, 4),
                     "pct_paths_profitable": round(float((pnl > 0).mean() * 100), 1)})
    ax.hist(pnl, bins=80, alpha=0.55, color=color, label=f"Realized {int(real_vol*100)}%")
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Hedged P&L per short call ($), daily rebalancing")
ax.set_ylabel("Paths")
ax.set_title("Short call sold at 20% vol: P&L depends on realized vol")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(ROOT / "charts/pnl_vs_realized_vol.png"); plt.close(fig)
R["vol_mismatch"] = mis_rows

# 6. Transaction costs (daily rebalancing, 5 bps per trade)
paths = hedge.simulate_paths(S0, T, mu, sigma, 63, N, seed=3)
no_cost = hedge.delta_hedge_pnl(paths, K, T, r, sigma, bs_call)
with_cost = hedge.delta_hedge_pnl(paths, K, T, r, sigma, bs_call, cost_bps=5)
R["transaction_costs"] = {"bps": 5, "mean_cost": round(float(no_cost.mean() - with_cost.mean()), 4),
                          "cost_pct_premium": round(float((no_cost.mean() - with_cost.mean()) / bs_call * 100), 2)}

(ROOT / "output/results.json").write_text(json.dumps(R, indent=2, default=float))
print(json.dumps(R, indent=2, default=float))
