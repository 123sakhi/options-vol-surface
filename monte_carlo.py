"""
Monte-Carlo pricing of European options under geometric Brownian motion,
used as an independent cross-check on the closed-form Black-Scholes price.

Under the risk-neutral measure the terminal spot is

    S_T = S_0 * exp( (r - q - 0.5*sigma^2) * T + sigma * sqrt(T) * Z ),   Z ~ N(0, 1)

and the option price is the discounted expected payoff, e^{-rT} * E[payoff].
"""

from __future__ import annotations

import numpy as np


def mc_price(S, K, T, r, sigma, option="call", q=0.0,
             n_sims=100_000, seed=None, antithetic=True):
    """Monte-Carlo price of a European option.

    Returns
    -------
    (price, std_error) : the estimate and its Monte-Carlo standard error, so
    you can report a confidence interval rather than a single number.
    """
    rng = np.random.default_rng(seed)

    if antithetic:
        # Variance reduction: use Z and -Z so errors partly cancel.
        half = n_sims // 2
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
    else:
        z = rng.standard_normal(n_sims)

    drift = (r - q - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * z
    S_T = S * np.exp(drift + diffusion)

    if option == "call":
        payoff = np.maximum(S_T - K, 0.0)
    elif option == "put":
        payoff = np.maximum(K - S_T, 0.0)
    else:
        raise ValueError("option must be 'call' or 'put'")

    discounted = np.exp(-r * T) * payoff
    price = discounted.mean()
    std_error = discounted.std(ddof=1) / np.sqrt(len(discounted))
    return price, std_error


def convergence_table(S, K, T, r, sigma, option="call", q=0.0,
                      sim_sizes=(1_000, 5_000, 25_000, 100_000, 500_000),
                      seed=42):
    """Return a list of (n_sims, mc_price, std_error) showing convergence."""
    rows = []
    for n in sim_sizes:
        price, se = mc_price(S, K, T, r, sigma, option, q, n_sims=n, seed=seed)
        rows.append((n, price, se))
    return rows


if __name__ == "__main__":
    from bs import bs_price

    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    analytic = bs_price(S, K, T, r, sigma, "call")
    print(f"Black-Scholes call = {analytic:.4f}\n")
    print(f"{'n_sims':>10} {'MC price':>10} {'std err':>9} {'abs error':>10}")
    for n, price, se in convergence_table(S, K, T, r, sigma, "call"):
        print(f"{n:>10} {price:>10.4f} {se:>9.4f} {abs(price - analytic):>10.4f}")
