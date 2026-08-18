"""
Delta-hedging simulation.

A market-maker who *sells* an option doesn't want the directional risk, so they
hedge it: hold `delta` shares of the underlying and re-balance as the spot
moves. In the Black-Scholes world, continuous re-hedging *replicates* the option
exactly, so the hedger's final profit and loss (P&L) is ~0. In reality we can
only re-hedge at discrete times, which leaves a residual "hedging error".

This script simulates that P&L for a short call and shows:
  1. how discrete hedging leaves a small, mean-zero error (tightening as we
     hedge more frequently), and
  2. one sample path: spot, the delta we hold, and the running hedge P&L.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bs import bs_price, greeks

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def simulate_hedge(S0, K, T, r, sigma, n_steps, rng, option="call",
                   return_path=False):
    """Simulate delta-hedging a SHORT option over one GBM path.

    We sell the option for its Black-Scholes price, then re-hedge `n_steps`
    times. Returns the final hedging P&L (ideally ~0). If ``return_path`` is
    set, also returns arrays of (spot, delta, running P&L) for plotting.
    """
    dt = T / n_steps
    premium = bs_price(S0, K, T, r, sigma, option)      # cash received for the option

    # Set up the initial hedge: hold delta0 shares; the rest sits in cash.
    S = S0
    delta = greeks(S, K, T, r, sigma, option)["delta"]
    cash = premium - delta * S                           # borrow to buy shares

    spots, deltas, pnls = [S], [delta], [0.0]

    for i in range(1, n_steps + 1):
        # 1) evolve the spot one step under risk-neutral GBM
        z = rng.standard_normal()
        S *= np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        cash *= np.exp(r * dt)                            # cash earns the risk-free rate
        tau = T - i * dt                                 # time left

        # 2) re-hedge to the new delta (0 at expiry)
        new_delta = 0.0 if tau <= 1e-9 else greeks(S, K, tau, r, sigma, option)["delta"]
        cash -= (new_delta - delta) * S                  # buy/sell shares
        delta = new_delta

        if return_path:
            portfolio = cash + delta * S                 # value of hedge (ex-option)
            spots.append(S)
            deltas.append(delta)
            pnls.append(portfolio)   # placeholder; final P&L computed below

    # At expiry: unwind shares into cash, then pay the option payoff.
    payoff = max(S - K, 0.0) if option == "call" else max(K - S, 0.0)
    final_pnl = cash + delta * S - payoff

    if return_path:
        # recompute a clean running P&L = hedge value minus option's current value
        return final_pnl, np.array(spots), np.array(deltas)
    return final_pnl


def run_distribution(S0, K, T, r, sigma, n_steps=252, n_paths=5000, seed=1,
                     option="call"):
    """Vectorised: hedge all `n_paths` paths simultaneously as numpy arrays,
    so cost is O(n_steps) Python iterations rather than O(n_steps * n_paths)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    premium = bs_price(S0, K, T, r, sigma, option)

    S = np.full(n_paths, float(S0))
    delta = greeks(S, K, T, r, sigma, option)["delta"]
    cash = premium - delta * S

    for i in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        S = S * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        cash *= np.exp(r * dt)
        tau = T - i * dt
        new_delta = (np.zeros_like(S) if tau <= 1e-9
                     else greeks(S, K, tau, r, sigma, option)["delta"])
        cash -= (new_delta - delta) * S
        delta = new_delta

    payoff = np.maximum(S - K, 0.0) if option == "call" else np.maximum(K - S, 0.0)
    return cash + delta * S - payoff


def main():
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.20
    premium = bs_price(S0, K, T, r, sigma, "call")
    print(f"Short 1 ATM call.  Black-Scholes premium received = {premium:.4f}\n")
    print(f"{'re-hedges':>10} {'mean P&L':>10} {'std P&L':>10}")
    for n_steps in (12, 52, 252, 1008):
        pnls = run_distribution(S0, K, T, r, sigma, n_steps=n_steps, n_paths=3000)
        print(f"{n_steps:>10} {pnls.mean():>10.4f} {pnls.std():>10.4f}")

    # ---- Figure: P&L distribution at daily hedging ----
    pnls = run_distribution(S0, K, T, r, sigma, n_steps=252, n_paths=5000)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pnls, bins=60, color="#1f4e79", alpha=0.85)
    ax.axvline(0, color="crimson", ls="--", label="perfect replication (0)")
    ax.axvline(pnls.mean(), color="orange", ls="-", lw=1.5,
               label=f"mean = {pnls.mean():.3f}")
    ax.set_xlabel("Final hedging P&L")
    ax.set_ylabel("Frequency")
    ax.set_title("Delta-hedging a short call: P&L over 5,000 paths (daily re-hedge)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(FIG_DIR, "delta_hedge_pnl.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    # ---- Figure: one sample path ----
    rng = np.random.default_rng(7)
    _, spots, deltas = simulate_hedge(S0, K, T, r, sigma, 252, rng, return_path=True)
    t = np.linspace(0, T, len(spots))
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(t, spots, color="#1f4e79", label="Spot")
    ax1.axhline(K, color="grey", ls="--", lw=1, label="strike")
    ax1.set_xlabel("Time (years)")
    ax1.set_ylabel("Spot", color="#1f4e79")
    ax2 = ax1.twinx()
    ax2.plot(t, deltas, color="#c55a11", label="Delta held")
    ax2.set_ylabel("Delta (shares hedged)", color="#c55a11")
    ax1.set_title("One hedged path: as spot moves, we adjust the delta we hold")
    fig.tight_layout()
    p2 = os.path.join(FIG_DIR, "delta_hedge_path.png")
    fig.savefig(p2, dpi=130)
    plt.close(fig)

    print(f"\nFigures written:\n  - {os.path.relpath(p1)}\n  - {os.path.relpath(p2)}")


if __name__ == "__main__":
    main()
