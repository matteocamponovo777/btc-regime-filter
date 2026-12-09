"""Data loading and feature engineering.

Every feature on day t uses only prices and volume known at the close of day t.
The trading position decided at the close of day t earns the return of day t+1
(see backtest.py), so no feature ever sees the return it is used to trade.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "btc_usd_daily.csv"
ANN = 365  # bitcoin trades every calendar day


def load_prices(path: Path = DATA) -> pd.DataFrame:
    """Daily BTC-USD OHLCV (Yahoo Finance, the copy used in the course's Session 8 lab).

    Falls back to downloading the same days with yfinance if the CSV is missing.
    """
    if Path(path).exists():
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    else:  # pragma: no cover - only used when the CSV was deleted
        import yfinance as yf

        df = yf.download("BTC-USD", start="2014-09-17", end="2026-11-16",
                         auto_adjust=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.index.name = "Date"
    df = df.sort_index()
    assert df.index.is_unique and df.notna().all().all(), "unexpected gaps in the price file"
    return df


def make_features(px: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking features describing the market state at each close."""
    r = np.log(px["Close"]).diff()
    f = pd.DataFrame(index=px.index)
    f["ret"] = r                                                     # today's log return (kept for the backtest)
    f["vol_7"] = r.rolling(7).std() * np.sqrt(ANN)                   # short-term realised volatility
    f["vol_30"] = r.rolling(30).std() * np.sqrt(ANN)                 # medium-term realised volatility
    f["vol_ratio"] = f["vol_7"] / f["vol_30"]                        # is volatility rising?
    f["downvol_30"] = r.clip(upper=0).rolling(30).std() * np.sqrt(ANN)  # downside volatility
    f["mom_30"] = r.rolling(30).sum()                                # 1-month trend
    f["mom_90"] = r.rolling(90).sum()                                # 3-month trend
    f["dd_180"] = px["Close"] / px["Close"].rolling(180).max() - 1   # distance from 6-month high
    f["ma200_gap"] = np.log(px["Close"] / px["Close"].rolling(200).mean())  # for the moving-average benchmark
    if {"High", "Low", "Volume"} <= set(px.columns):                 # only used by the supervised benchmark
        hl = np.log(px["High"] / px["Low"])
        f["park_14"] = np.sqrt((hl ** 2).rolling(14).mean() / (4 * np.log(2)) * ANN)  # Parkinson range volatility
        lv = np.log(px["Volume"])
        f["vol_z"] = (lv - lv.rolling(90).mean()) / lv.rolling(90).std()  # abnormal trading volume
    return f.dropna()


# Features the regime model sees (kept small so the regimes stay interpretable).
REGIME_FEATURES = ["vol_30", "mom_30", "dd_180", "vol_ratio"]   # close prices only, so the model transfers to other coins
# The supervised benchmark gets everything except the raw return.
SUPERVISED_FEATURES = ["vol_7", "vol_30", "vol_ratio", "downvol_30", "park_14",
                       "mom_30", "mom_90", "dd_180", "vol_z", "ma200_gap"]
