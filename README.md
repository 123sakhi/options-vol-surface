# Options Pricing & the Implied Volatility Surface

A from-scratch implementation of Black–Scholes option pricing, the Greeks, and
implied-volatility inversion, applied to **live market data** to reconstruct the
**volatility smile and surface** — and cross-checked with a **Monte-Carlo**
pricer.

Built with only `numpy` / `scipy` (no options-pricing library): the maths is
implemented and validated directly.

![Volatility surface](figures/volatility_surface.png)

---

## The question

Black–Scholes assumes a single, constant volatility. Real option markets don't:
the volatility *implied* by traded prices varies systematically with strike and
maturity. This project measures that structure from live prices and asks **what
the shape of the surface tells us about how the market prices risk.**

## Data

- **Source:** SPY (S&P 500 ETF) option chain, live from Yahoo Finance via
  `yfinance`. A synthetic fallback (a known skewed surface) runs automatically
  when offline, so the pipeline always produces output.
- **Risk-free rate:** 13-week US T-bill yield (`^IRX`).
- Quotes are cleaned to the liquid region (mid price from bid/ask, open-interest
  / volume filter, moneyness 0.85–1.15).

## Methodology

1. **Black–Scholes–Merton** pricing and analytical **Greeks** (delta, gamma,
   vega, theta, rho) — `bs.py`. Validated against Hull's textbook value
   (S=K=100, r=5%, σ=20% → call = 10.4506) and put–call parity.
2. **Implied volatility** by numerically inverting Black–Scholes with Brent's
   method, with arbitrage-bound and no-solution handling — `bs.py`.
3. **Volatility smile & surface** — invert every liquid quote to an implied vol
   and plot IV against moneyness (smile) and against moneyness × maturity
   (surface), interpolated onto a grid — `main.py`.
4. **Monte-Carlo** pricing under risk-neutral GBM with antithetic variates,
   shown converging to the closed-form price with 95% confidence intervals —
   `monte_carlo.py`.

## Results

| | |
|---|---|
| ![Smile](figures/volatility_smile.png) | ![MC convergence](figures/mc_convergence.png) |

- **Volatility smile / skew** (left): implied vol is highest for downside
  (out-of-the-money put) strikes, falls to a minimum near at-the-money, and
  ticks up again for far out-of-the-money calls.
- **Monte-Carlo convergence** (right): the simulated price converges to the
  Black–Scholes price as the number of paths grows, and the confidence interval
  narrows as expected (error ∝ 1/√N).
- **Greeks** (`figures/greeks.png`): delta and gamma of a call across spot.
- **Delta-hedging** (`figures/delta_hedge_pnl.png`): selling a call and
  re-hedging its delta produces a P&L centred on zero — the option is
  *replicated*. Re-hedging more often shrinks the residual error (std dev falls
  from ~1.90 with monthly hedging to ~0.22 with ~4× daily), the discrete-time
  version of Black–Scholes' continuous replication argument.

## Key finding

SPY shows a pronounced **volatility skew** — the market charges materially more
implied volatility for downside protection than for equivalent upside. This is
consistent with investors pricing **crash risk** more richly than Black–Scholes'
constant-volatility assumption allows, and is exactly the structure a trader or
market-maker must account for when quoting and hedging options.

## Limitations (honest notes)

- European-exercise pricing only; SPY options are American (early-exercise
  premium ignored) and dividends are approximated via the yield term.
- A single point-in-time snapshot of quotes; the far-OTM wings are noisier
  because those strikes are less liquid (wide bid/ask).
- Implied vols are inverted from mid prices, not adjusted for the bid/ask spread.

## Run it

```bash
pip install -r requirements.txt
python bs.py            # unit sanity checks (pricing, parity, IV round-trip)
python monte_carlo.py   # MC vs Black-Scholes convergence table
python main.py          # builds the IV table and writes all figures to figures/
```

## Files

| File | Purpose |
|------|---------|
| `bs.py` | Black–Scholes pricing, Greeks, implied-vol solver |
| `monte_carlo.py` | Monte-Carlo European-option pricer + convergence |
| `data.py` | Live option-chain loader (+ synthetic fallback) → IV table |
| `main.py` | End-to-end run; generates the smile / surface / MC / Greeks figures |
| `delta_hedge.py` | Delta-hedging simulation of a short call (replication P&L) |

## References

- J. Hull, *Options, Futures and Other Derivatives*.
- Black & Scholes (1973), "The Pricing of Options and Corporate Liabilities".
