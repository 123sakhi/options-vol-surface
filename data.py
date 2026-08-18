"""
Load an option chain and turn it into a tidy table of implied volatilities.

Primary source: live data from Yahoo Finance via ``yfinance``.
Fallback: a synthetic-but-realistic chain (with a volatility skew and term
structure) so the whole pipeline still runs and produces plots offline.

Output of ``build_iv_table`` is a DataFrame with columns:
    expiry, T, strike, moneyness (K/S), option, mid, iv
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from bs import bs_price, implied_vol


# --------------------------------------------------------------------------- #
# Risk-free rate                                                             #
# --------------------------------------------------------------------------- #
def get_risk_free_rate(default=0.043):
    """13-week T-bill yield from Yahoo (^IRX, quoted in %). Falls back to a
    constant if unavailable."""
    try:
        import yfinance as yf
        irx = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
        if len(irx):
            return float(irx.iloc[-1]) / 100.0
    except Exception:
        pass
    return default


# --------------------------------------------------------------------------- #
# Live data (Yahoo Finance)                                                  #
# --------------------------------------------------------------------------- #
def fetch_live_chain(ticker="SPY", max_expiries=24, option="call"):
    """Fetch and clean an option chain from Yahoo Finance.

    Returns (spot, r, DataFrame) or raises on failure so the caller can fall
    back to synthetic data.
    """
    import yfinance as yf

    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="1d")["Close"].iloc[-1])
    r = get_risk_free_rate()
    today = dt.date.today()

    frames = []
    for expiry in tk.options[:max_expiries]:
        chain = tk.option_chain(expiry)
        df = chain.calls if option == "call" else chain.puts
        df = df.copy()
        exp_date = dt.date.fromisoformat(expiry)
        T = (exp_date - today).days / 365.0
        if T <= 0:
            continue
        df["expiry"] = expiry
        df["T"] = T
        df["option"] = option
        # mid price from bid/ask; fall back to lastPrice
        df["mid"] = np.where(
            (df["bid"] > 0) & (df["ask"] > 0),
            0.5 * (df["bid"] + df["ask"]),
            df["lastPrice"],
        )
        # keep reasonably liquid, non-degenerate quotes. Open interest is a
        # broader liquidity gate than daily volume, so longer-dated expiries
        # (which trade less often) still make it into the term structure.
        liquid = (df["openInterest"].fillna(0) > 10) | (df["volume"].fillna(0) > 0)
        df = df[(df["mid"] > 0.05) & liquid]
        frames.append(df[["expiry", "T", "strike", "option", "mid"]])

    if not frames:
        raise RuntimeError("no usable option rows returned")

    out = pd.concat(frames, ignore_index=True)
    out["moneyness"] = out["strike"] / spot
    # focus on the liquid region around the money (0.85x - 1.15x spot)
    out = out[(out["moneyness"] > 0.85) & (out["moneyness"] < 1.15)]
    return spot, r, out


# --------------------------------------------------------------------------- #
# Synthetic fallback                                                          #
# --------------------------------------------------------------------------- #
def synthetic_chain(spot=100.0, r=0.043, option="call"):
    """Generate a realistic chain from a known skewed vol surface, then price
    it with Black-Scholes so the inversion step has something to recover."""
    strikes = np.linspace(0.85 * spot, 1.15 * spot, 25)
    maturities = np.array([1, 2, 3, 6, 9, 12]) / 12.0  # months -> years
    rows = []
    for T in maturities:
        for K in strikes:
            m = K / spot
            # skew: OTM puts (low strikes) richer; mild term structure
            true_iv = 0.18 + 0.35 * (1 - m) + 0.03 * np.sqrt(T)
            price = bs_price(spot, K, T, r, true_iv, option)
            rows.append({"expiry": f"T={T:.2f}", "T": T, "strike": K,
                         "option": option, "mid": float(price),
                         "moneyness": m})
    return spot, r, pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Build the implied-vol table                                                #
# --------------------------------------------------------------------------- #
def build_iv_table(ticker="SPY", option="call", prefer_live=True):
    """Return (spot, r, DataFrame with an ``iv`` column, source_label)."""
    source = "synthetic"
    spot = r = df = None
    if prefer_live:
        try:
            spot, r, df = fetch_live_chain(ticker, option=option)
            source = f"Yahoo Finance ({ticker}, live)"
        except Exception as exc:  # offline / rate-limited / no data
            print(f"[data] live fetch failed ({exc}); using synthetic data.")
    if df is None:
        spot, r, df = synthetic_chain(option=option)

    df = df.copy()
    df["iv"] = [
        implied_vol(row.mid, spot, row.strike, row.T, r, option)
        for row in df.itertuples()
    ]
    df = df.dropna(subset=["iv"])
    df = df[(df["iv"] > 0.01) & (df["iv"] < 3.0)]  # drop nonsense inversions
    return spot, r, df.reset_index(drop=True), source


if __name__ == "__main__":
    spot, r, df, source = build_iv_table()
    print(f"Source: {source}   Spot: {spot:.2f}   r: {r:.3%}")
    print(f"Rows with valid IV: {len(df)}")
    print(df.head(8).to_string(index=False))
