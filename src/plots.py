"""Figures for the paper (static PNGs, colour-blind-safe palette, one y-axis per panel)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"Regime filter (GMM)": "#257de0", "Buy and hold": "#f47230", "200-day MA": "#00b894",
       "Vol targeting 50%": "#f2a600", "Vol threshold rule": "#ee7fac", "XGBoost classifier": "#6a4ce2", "Trailing stop-loss 10/30": "#008a17"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def equity_and_drawdown(nets, names, period, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for n in names:
        r = nets[n].loc[period[0]:period[1]]
        eq = (1 + r).cumprod()
        a1.plot(eq.index, eq, lw=1.6, color=COL[n], label=n)
        a1.annotate(f"{eq.iloc[-1]:.1f}x", (eq.index[-1], eq.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=8)
        dd = eq / eq.cummax() - 1
        a2.plot(dd.index, dd * 100, lw=1.2, color=COL[n])
        i = dd.idxmin()
        a2.annotate(f"{dd.min():.0%}", (i, dd.min() * 100), xytext=(0, -10), textcoords="offset points",
                    ha="center", color=INK, fontsize=8)
    a1.set_yscale("log")
    a1.set_ylabel("Growth of $1 (log scale)")
    a1.legend(loc="upper left")
    a1.set_title(f"Out-of-sample {period[0][:4]}-{period[1][:4]}, net of 10 bp costs", loc="left", color=INK, fontsize=10)
    a2.set_ylabel("Drawdown (%)")
    a2.set_ylim(top=0)
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path)
    plt.close(fig)


def price_exposure(close, w, period, path):
    c = close.loc[period[0]:period[1]]
    w = w.reindex(c.index).ffill()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    a1.plot(c.index, c, lw=1.0, color=INK)
    off = (w < 0.5).astype(int)
    starts = c.index[(off.diff() == 1)]
    ends = c.index[(off.diff() == -1)]
    if off.iloc[0] == 1:
        starts = starts.insert(0, c.index[0])
    if len(ends) < len(starts):
        ends = ends.append(pd.DatetimeIndex([c.index[-1]]))
    for s, e in zip(starts, ends):
        a1.axvspan(s, e, color=COL["Buy and hold"], alpha=0.15, lw=0)
    a1.set_yscale("log")
    a1.set_ylabel("BTC-USD (log scale)")
    a1.set_title("BTC price; shaded = model mostly in cash (exposure < 50%)", loc="left", color=INK, fontsize=10)
    a2.fill_between(w.index, 0, w, color=COL["Regime filter (GMM)"], lw=0, alpha=0.8, step="post")
    a2.set_ylim(0, 1)
    a2.set_ylabel("BTC exposure")
    a2.xaxis.set_major_locator(mdates.YearLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path)
    plt.close(fig)


def risk_return(tab, path):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for n, r in tab.iterrows():
        ax.scatter(-r["Max drawdown"] * 100, r["Sharpe"], s=60, color=COL[n], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(n, (-r["Max drawdown"] * 100, r["Sharpe"]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Maximum drawdown (%, lower is better)")
    ax.set_ylabel("Sharpe ratio (higher is better)")
    ax.set_title("Test period 2020-2026: reward vs worst loss", loc="left", color=INK, fontsize=10)
    ax.set_xlim(left=20)
    fig.savefig(path)
    plt.close(fig)
