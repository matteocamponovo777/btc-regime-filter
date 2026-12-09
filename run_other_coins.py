"""Out-of-sample robustness: apply the BTC regime model, unchanged, to other cryptocurrencies.

    python run_other_coins.py     # ~5 minutes

Prices are Coin Metrics Community Network Data (daily reference price, USD, CC BY-NC 4.0),
https://github.com/coinmetrics/data. Two-column copies are kept in data/coinmetrics/;
if they are missing they are downloaded again. Coin Metrics' own BTC series is included
as an independent-vendor check of the main result.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from backtest import metrics, run
from features import make_features
from models import buy_hold, ma200, vol_target
from run_all import COST_BPS, START, regime_committee

COINS = {"btc": "Bitcoin (Coin Metrics, from 2014-09-17)", "btc_long": "Bitcoin (Coin Metrics, from 2010)", "eth": "Ether", "ltc": "Litecoin", "xrp": "XRP", "doge": "Dogecoin"}
DATA = ROOT / "data" / "coinmetrics"
URL = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/{}.csv"
TEST = ("2020-01-01", "2026-05-23")       # last day available in the Coin Metrics community files


def load(coin):
    trim = coin == "btc"   # same start as the Yahoo file, so only the data vendor differs
    coin = "btc" if coin == "btc_long" else coin
    p = DATA / f"{coin}_usd_daily.csv"
    if not p.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        d = pd.read_csv(URL.format(coin), usecols=["time", "PriceUSD"]).dropna()
        d.columns = ["Date", "Close"]
        d.to_csv(p, index=False)
    px = pd.read_csv(p, parse_dates=["Date"], index_col="Date").asfreq("D").ffill()
    if trim:
        px = px.loc["2014-09-17":]
    return px


def main():
    rows = []
    for coin, name in COINS.items():
        px = load(coin)
        f = make_features(px)
        w_reg, _ = regime_committee(f)
        strats = {"Regime filter (GMM)": w_reg, "Buy and hold": buy_hold(f),
                  "200-day MA": ma200(f), "Vol targeting 50%": vol_target(f, 0.5)}
        for s, w in strats.items():
            m = metrics(run(w.loc[START:], f["ret"], COST_BPS).loc[TEST[0]:TEST[1]])
            rows.append({"coin": name, "strategy": s, **{k: m[k] for k in
                         ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Avg exposure", "Turnover / yr"]}})
        print(f"{name}: done")
    out = pd.DataFrame(rows)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "tables" / "other_coins_test.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
