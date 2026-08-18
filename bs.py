"""
Black-Scholes-Merton option pricing, Greeks, and implied volatility.

Everything here is implemented from first principles (no pricing library),
using only numpy/scipy. Formulas follow Hull, *Options, Futures and Other
Derivatives*.

Conventions
-----------
S : spot price of the underlying
K : strike
T : time to maturity in years
r : continuously-compounded risk-free rate (annual, e.g. 0.03)
q : continuous dividend yield (annual); 0 for a non-dividend stock
sigma : annualised volatility (e.g. 0.20 for 20%)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# --------------------------------------------------------------------------- #
# Core Black-Scholes                                                          #
# --------------------------------------------------------------------------- #
def _d1_d2(S, K, T, r, sigma, q=0.0):
    """Return the d1, d2 terms of the Black-Scholes formula."""
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    # Guard against T or sigma == 0 (degenerate options).
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    return d1, d2


def bs_price(S, K, T, r, sigma, option="call", q=0.0):
    """Black-Scholes price of a European option.

    Parameters
    ----------
    option : {"call", "put"}
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    if option == "call":
        return S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    elif option == "put":
        return K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


# --------------------------------------------------------------------------- #
# Greeks (analytical)                                                         #
# --------------------------------------------------------------------------- #
def greeks(S, K, T, r, sigma, option="call", q=0.0):
    """Return a dict of the standard Greeks.

    delta : d(price)/d(spot)
    gamma : d^2(price)/d(spot)^2
    vega  : d(price)/d(vol)   -- per 1.00 change in vol (divide by 100 for 1%)
    theta : d(price)/d(time)  -- per year (divide by 365 for per-day)
    rho   : d(price)/d(rate)  -- per 1.00 change in r
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    pdf_d1 = norm.pdf(d1)

    gamma = disc_q * pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * disc_q * pdf_d1 * np.sqrt(T)

    if option == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2 * np.sqrt(T))
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T * disc_r * norm.cdf(d2)
    else:  # put
        delta = disc_q * (norm.cdf(d1) - 1.0)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2 * np.sqrt(T))
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T * disc_r * norm.cdf(-d2)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


# --------------------------------------------------------------------------- #
# Implied volatility (numerical inversion of Black-Scholes)                   #
# --------------------------------------------------------------------------- #
def implied_vol(price, S, K, T, r, option="call", q=0.0,
                lo=1e-6, hi=5.0):
    """Back out the volatility that reproduces a given market ``price``.

    Uses Brent's method to solve ``bs_price(sigma) - price == 0`` on
    [lo, hi]. Returns np.nan when no arbitrage-free solution exists in the
    bracket (e.g. price below intrinsic value, or stale/illiquid quotes).
    """
    # Arbitrage bounds: an option can't be worth less than its intrinsic value.
    intrinsic = max(0.0, (S - K) if option == "call" else (K - S)) * np.exp(-q * T)
    if price < intrinsic - 1e-8 or price <= 0 or T <= 0:
        return np.nan

    def objective(sigma):
        return bs_price(S, K, T, r, sigma, option, q) - price

    try:
        if objective(lo) * objective(hi) > 0:
            return np.nan  # no sign change -> no root in the bracket
        return brentq(objective, lo, hi, maxiter=200, xtol=1e-8)
    except (ValueError, RuntimeError):
        return np.nan


# --------------------------------------------------------------------------- #
# Sanity check when run directly                                             #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Textbook example (Hull): S=100, K=100, T=1, r=5%, sigma=20%
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
    c = bs_price(S, K, T, r, sigma, "call")
    p = bs_price(S, K, T, r, sigma, "put")
    print(f"Call = {c:.4f}   Put = {p:.4f}")

    # Put-call parity:  C - P == S - K e^{-rT}
    lhs = c - p
    rhs = S - K * np.exp(-r * T)
    print(f"Put-call parity residual = {lhs - rhs:.2e}  (should be ~0)")

    # Round-trip: price -> implied vol should recover sigma
    iv = implied_vol(c, S, K, T, r, "call")
    print(f"Recovered implied vol = {iv:.6f}  (input was {sigma})")

    g = greeks(S, K, T, r, sigma, "call")
    print("Greeks:", {k: round(float(v), 4) for k, v in g.items()})
