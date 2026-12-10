# Options Pricing, Volatility Smile & Delta-Hedging Simulation

[![tests](https://github.com/nairbha000/options-pricing/actions/workflows/tests.yml/badge.svg)](https://github.com/nairbha000/options-pricing/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A from-scratch Python toolkit for pricing European and American options, computing the Greeks, backing out implied volatility, and testing how well delta hedging actually works when markets don't follow textbook assumptions.

## Questions

1. Does a binomial tree converge to Black-Scholes, and how fast?
2. What does a volatility smile look like when volatility itself is random?
3. How much risk is left in a delta hedge, and how does it shrink as you rebalance more often?
4. What happens to an options seller who sells at one volatility and the market realizes another?

## Key findings

Base contract: 3-month at-the-money call, spot 100, strike 100, 4% rate, 20% volatility. Black-Scholes price: **$4.49**.

| Result | Number |
|---|---|
| Binomial tree error at 2,000 steps | **$0.0005** (error falls ≈ 1/steps) |
| American put early-exercise premium | **$0.08** over the European put |
| Analytic vs. finite-difference Greeks | max relative error **0.002%** |
| Heston volatility skew (80 vs. 120 strike) | **26.0% vs. 14.0%** implied vol, a **12-point** skew |
| Hedged P&L risk, monthly → 4x daily rebalancing | **41.1% → 4.9%** of the premium |
| Short call sold at 20% vol, realized 25% | mean loss **$1.00** per call, **97.8%** of paths lose |
| Short call sold at 20% vol, realized 15% | mean gain **$0.99** per call, **99.8%** of paths profit |
| 5 bps transaction costs, daily rebalancing | eats **4.1%** of the premium |

### 1. Binomial convergence
![Binomial convergence](charts/binomial_convergence.png)

The Cox-Ross-Rubinstein tree halves its error every time the step count doubles, landing within half a cent of Black-Scholes at 2,000 steps. The same tree prices American puts, which are worth $0.08 more than European puts here because early exercise can be optimal.

### 2. Volatility smile
![Volatility smile](charts/volatility_smile.png)

Black-Scholes assumes one constant volatility. Pricing options under the Heston stochastic-volatility model (vol of vol 0.6, spot-vol correlation −0.7) and inverting Black-Scholes at each strike produces the downside skew seen in equity index markets: low strikes trade at much higher implied vol than high strikes.

### 3. Hedging error vs. rebalancing frequency
![Hedge error](charts/hedge_error_vs_frequency.png)

Across 20,000 simulated price paths, the spread of the hedged P&L falls with the square root of the number of rebalances. Hedging only monthly leaves 41% of the premium at risk; four times a day leaves 4.9%.

### 4. Selling at the wrong volatility
![P&L vs realized vol](charts/pnl_vs_realized_vol.png)

A delta-hedged short call is a bet on realized volatility. Selling at 20% when the market realizes 25% loses about $1.00 per option on average, almost exactly the Black-Scholes price gap between 20% and 25% vol ($0.99). The simulation confirms the theory: the hedge removes direction, not volatility risk.

## Project structure

```
src/options/bs.py        Black-Scholes prices, Greeks, implied volatility (Brent root-finding)
src/options/binomial.py  Cox-Ross-Rubinstein tree, European and American
src/options/heston.py    Heston semi-analytic call prices (characteristic function)
src/options/hedge.py     GBM path simulation and discrete delta-hedging P&L with transaction costs
run_analysis.py          Runs every experiment, saves charts/ and output/results.json
tests/                   11 pytest checks, run on every push by GitHub Actions
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python run_analysis.py
```

## Tests

The test suite checks the pricing code against known answers: Hull's textbook Black-Scholes example, put-call parity, binomial convergence, American ≥ European, analytic delta vs. finite differences, implied-vol round trips from 5% to 150% vol, Heston collapsing to Black-Scholes when vol of vol goes to zero, and a fairly hedged option having near-zero average P&L.

## Limitations

- Stock paths are simulated with constant volatility (geometric Brownian motion), except in the Heston smile experiment; real markets have jumps and volatility clustering.
- Hedging ignores bid-ask spreads beyond a flat basis-point cost, and assumes the stock can be traded at any size.
- The smile comes from an illustrative parameter set, not a fit to live option quotes.
