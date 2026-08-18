"""
End-to-end run: build the implied-vol table, then produce the three headline
figures (volatility smile, volatility surface, Monte-Carlo convergence) plus a
Greeks illustration. Figures are written to ./figures/.

Run:  python main.py
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # write files without a display
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from bs import bs_price, greeks
from monte_carlo import convergence_table
from data import build_iv_table

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_smile(df, spot, source):
    """IV vs moneyness for the single expiry with the most quotes."""
    best_expiry = df["expiry"].value_counts().idxmax()
    sub = df[df["expiry"] == best_expiry].sort_values("moneyness")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sub["moneyness"], sub["iv"] * 100, "o-", ms=4, color="#1f4e79")
    ax.axvline(1.0, color="grey", ls="--", lw=1, label="at-the-money")
    ax.set_xlabel("Moneyness  (strike / spot)")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title(f"Volatility smile — expiry {best_expiry}\n{source}, spot={spot:.2f}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "volatility_smile.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path, best_expiry


def plot_surface(df, source):
    """3-D implied-volatility surface over (moneyness, maturity)."""
    # keep a clean region (drop 0-day noise and far wings)
    d = df[(df["T"] > 0.02) & (df["moneyness"].between(0.88, 1.12))]
    x, y, z = d["moneyness"].values, d["T"].values, d["iv"].values * 100

    xi = np.linspace(x.min(), x.max(), 40)
    yi = np.linspace(y.min(), y.max(), 40)
    XI, YI = np.meshgrid(xi, yi)
    ZI = griddata((x, y), z, (XI, YI), method="linear")

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(XI, YI, ZI, cmap="viridis", edgecolor="none",
                           antialiased=True)
    ax.set_xlabel("Moneyness (K/S)")
    ax.set_ylabel("Maturity (years)")
    ax.set_zlabel("Implied vol (%)")
    ax.set_title(f"Implied volatility surface\n{source}")
    fig.colorbar(surf, shrink=0.5, aspect=12, label="IV (%)")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "volatility_surface.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_mc_convergence(spot, r):
    """Monte-Carlo price converging to the closed-form Black-Scholes price."""
    K, T, sigma = spot, 0.5, 0.20
    analytic = bs_price(spot, K, T, r, sigma, "call")
    rows = convergence_table(spot, K, T, r, sigma, "call",
                             sim_sizes=(500, 2000, 8000, 32000, 128000, 512000))
    ns = [n for n, _, _ in rows]
    prices = [p for _, p, _ in rows]
    errs = [1.96 * se for _, _, se in rows]  # 95% CI half-width

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(ns, prices, yerr=errs, fmt="o-", capsize=4, color="#1f4e79",
                label="Monte-Carlo (95% CI)")
    ax.axhline(analytic, color="crimson", ls="--", label=f"Black-Scholes = {analytic:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulations")
    ax.set_ylabel("Call price")
    ax.set_title("Monte-Carlo converges to Black-Scholes")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "mc_convergence.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_greeks(spot, r):
    """Delta and gamma of a call across spot — a quick derivatives illustration."""
    K, T, sigma = spot, 0.25, 0.20
    S_range = np.linspace(0.7 * spot, 1.3 * spot, 200)
    g = greeks(S_range, K, T, r, sigma, "call")

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(S_range, g["delta"], color="#1f4e79", label="Delta")
    ax1.set_xlabel("Spot")
    ax1.set_ylabel("Delta", color="#1f4e79")
    ax1.axvline(K, color="grey", ls="--", lw=1)
    ax2 = ax1.twinx()
    ax2.plot(S_range, g["gamma"], color="#c55a11", label="Gamma")
    ax2.set_ylabel("Gamma", color="#c55a11")
    ax1.set_title("Call Delta and Gamma vs spot (K at dashed line)")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "greeks.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    print("Building implied-volatility table...")
    spot, r, df, source = build_iv_table(ticker="SPY", option="call")
    print(f"  Source : {source}")
    print(f"  Spot   : {spot:.2f}   Risk-free: {r:.3%}")
    print(f"  Valid IV points: {len(df)}")

    print("\nGenerating figures...")
    p1, expiry = plot_smile(df, spot, source)
    p2 = plot_surface(df, source)
    p3 = plot_mc_convergence(spot, r)
    p4 = plot_greeks(spot, r)

    atm = df.iloc[(df["moneyness"] - 1.0).abs().argmin()]
    print(f"\nAt-the-money IV ~ {atm['iv']:.1%} (expiry {atm['expiry']})")
    print("Figures written:")
    for p in (p1, p2, p3, p4):
        print("  -", os.path.relpath(p, os.path.dirname(__file__)))
    print("\nDone.")


if __name__ == "__main__":
    main()
