"""Backtest engine and performance metrics.

Timing convention: the exposure w_t is computed from information at the close of day t
and held during day t+1. Strategy return on day t+1 = w_t * BTC simple return(t+1)
minus cost * |w_t - w_{t-1}|. Cash earns 0 (a conservative choice, stated in the paper).
"""
import numpy as np
import pandas as pd

ANN = 365


def run(weights: pd.Series, log_ret: pd.Series, cost_bps: float = 10.0) -> pd.DataFrame:
    w = weights.reindex(log_ret.index).ffill().fillna(0.0)
    w_held = w.shift(1).fillna(0.0)              # position held during each day
    simple = np.expm1(log_ret)
    turnover = w_held.diff().abs().fillna(w_held.abs())
    gross = w_held * simple
    net = gross - turnover * cost_bps / 1e4
    return pd.DataFrame({"w": w_held, "gross": gross, "net": net, "turnover": turnover})


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def metrics(bt: pd.DataFrame, col: str = "net") -> dict:
    r = bt[col]
    years = len(r) / ANN
    eq = (1 + r).prod()
    cagr = eq ** (1 / years) - 1
    vol = r.std() * np.sqrt(ANN)
    sharpe = r.mean() * ANN / vol if vol > 0 else np.nan
    down = r[r < 0].std() * np.sqrt(ANN)
    mdd = max_drawdown(r)
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": r.mean() * ANN / down if down > 0 else np.nan,
        "Max drawdown": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Worst day": r.min(),
        "Avg exposure": bt["w"].mean(),
        "Turnover / yr": bt["turnover"].sum() / years,
        "Cost drag / yr": (bt["gross"] - bt["net"]).sum() / years,
    }


def block_bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, block: int = 20,
                                n: int = 2000, seed: int = 0) -> tuple:
    """Circular block bootstrap of Sharpe(a) - Sharpe(b) on paired daily returns.

    Returns (difference, 95% CI low, 95% CI high, one-sided p-value that the difference <= 0).
    Blocks keep volatility clustering intact, which an i.i.d. bootstrap would destroy.
    """
    rng = np.random.default_rng(seed)
    x = np.column_stack([a.values, b.values])
    T = len(x)

    def sr(m):
        return m.mean(0) / m.std(0, ddof=1) * np.sqrt(ANN)

    base = sr(x)
    diffs = np.empty(n)
    nb = int(np.ceil(T / block))
    for i in range(n):
        starts = rng.integers(0, T, nb)
        idx = (starts[:, None] + np.arange(block)).ravel()[:T] % T
        s = sr(x[idx])
        diffs[i] = s[0] - s[1]
    d = base[0] - base[1]
    return d, np.quantile(diffs, 0.025), np.quantile(diffs, 0.975), float((diffs <= 0).mean())
