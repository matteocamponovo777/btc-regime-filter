"""Reproduce every table and figure of the paper.

    python run_all.py            # ~3-5 minutes on a laptop

Outputs go to results/tables/*.csv and results/figures/*.png.
Design choices (features, mapping, K grid, costs) were fixed on the development
period 2017-2019; 2020-01-01 .. 2026-11-15 is the out-of-sample test period.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from backtest import block_bootstrap_sharpe_diff, max_drawdown, metrics, run
from features import REGIME_FEATURES, load_prices, make_features
from models import (RegimeConfig, buy_hold, ma200, regime_exposure, trailing_stop, vol_target,
                    vol_threshold, xgb_exposure)
import plots

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

START = "2017-01-01"                       # first out-of-sample trading day (models need ~2 years of history)
DEV = ("2017-01-01", "2019-12-31")
TEST = ("2020-01-01", "2026-11-15")
FULL = ("2017-01-01", "2026-11-15")
COST_BPS = 10.0
KS, SEEDS = (2, 3, 4), (0, 1, 2)


def regime_committee(feat, every=30):
    """Average exposure of 9 Gaussian-mixture regime models (K = 2, 3, 4 x 3 seeds)."""
    def one(k, s):
        cfg = RegimeConfig(k=k, mapping="bear", features=REGIME_FEATURES, seed=s)
        return (k, s), regime_exposure(feat, START, every, cfg, return_states=True)
    parts = dict(Parallel(n_jobs=-1)(delayed(one)(k, s) for k in KS for s in SEEDS))
    w = sum(p[0] for p in parts.values()) / len(parts)
    return w, parts


def table(strats, ret, period, cost=COST_BPS):
    rows = {}
    for name, w in strats.items():
        bt = run(w, ret, cost).loc[period[0]:period[1]]
        rows[name] = metrics(bt)
    return pd.DataFrame(rows).T


def main():
    px = load_prices()
    f = make_features(px)
    ret = f["ret"]
    print(f"data: {px.index[0].date()} .. {px.index[-1].date()}, {len(px)} days; features from {f.index[0].date()}")

    print("fitting regime models (walk-forward) ...")
    w_reg, parts = regime_committee(f)
    print("fitting XGBoost benchmark (walk-forward) ...")
    w_xgb = xgb_exposure(f, START)

    strats = {
        "Regime filter (GMM)": w_reg,
        "Buy and hold": buy_hold(f),
        "200-day MA": ma200(f),
        "Vol targeting 50%": vol_target(f, 0.5),
        "Vol threshold rule": vol_threshold(f),
        "XGBoost classifier": w_xgb,
        "Trailing stop-loss 10/30": trailing_stop(f, px["Close"], 0.10, 0.30, START),   # best 2017-2019 setting of the grid below
    }
    strats = {k: v.loc[START:] for k, v in strats.items()}

    # 1. main results ---------------------------------------------------------
    for tag, per in [("dev", DEV), ("test", TEST), ("full", FULL)]:
        t = table(strats, ret, per)
        t.to_csv(TAB / f"performance_{tag}.csv", float_format="%.4f", index_label="Strategy")
        print(f"\n=== {tag} {per}\n", t[["CAGR", "Sharpe", "Max drawdown", "Calmar", "Avg exposure", "Turnover / yr"]].round(3))

    # 2. statistical tests on the test period ------------------------------------
    bts = {k: run(v, ret, COST_BPS).loc[TEST[0]:TEST[1]]["net"] for k, v in strats.items()}
    rows = []
    for bench in ["Buy and hold", "200-day MA", "Vol targeting 50%", "Trailing stop-loss 10/30"]:
        d, lo, hi, p = block_bootstrap_sharpe_diff(bts["Regime filter (GMM)"], bts[bench])
        rows.append({"vs": bench, "Sharpe diff": d, "CI 2.5%": lo, "CI 97.5%": hi, "p (diff<=0)": p})
    pd.DataFrame(rows).to_csv(TAB / "bootstrap_sharpe_test.csv", index=False, float_format="%.4f")
    rng = np.random.default_rng(1)
    a, b = bts["Regime filter (GMM)"].values, bts["Buy and hold"].values
    T, blk = len(a), 20
    mdd_diff = []
    for _ in range(2000):
        idx = (rng.integers(0, T, T // blk + 1)[:, None] + np.arange(blk)).ravel()[:T] % T
        mdd_diff.append(max_drawdown(pd.Series(a[idx])) - max_drawdown(pd.Series(b[idx])))
    mdd_diff = np.array(mdd_diff)
    pd.DataFrame([{"MDD regime - MDD buy&hold (point)": max_drawdown(bts["Regime filter (GMM)"]) - max_drawdown(bts["Buy and hold"]),
                   "CI 2.5%": np.quantile(mdd_diff, .025), "CI 97.5%": np.quantile(mdd_diff, .975),
                   "share of resamples with smaller drawdown": (mdd_diff > 0).mean()}]
                 ).to_csv(TAB / "bootstrap_drawdown_test.csv", index=False, float_format="%.4f")

    # 3. transaction-cost sensitivity (test) --------------------------------------
    rows = []
    for c in [0, 10, 25, 50]:
        t = table({k: strats[k] for k in ["Regime filter (GMM)", "Buy and hold", "200-day MA", "XGBoost classifier", "Trailing stop-loss 10/30"]}, ret, TEST, c)
        for name, r in t.iterrows():
            rows.append({"cost_bps": c, "strategy": name, "Sharpe": r["Sharpe"], "CAGR": r["CAGR"], "Max drawdown": r["Max drawdown"]})
    pd.DataFrame(rows).to_csv(TAB / "cost_sensitivity_test.csv", index=False, float_format="%.4f")

    # 4. calendar-year returns ----------------------------------------------------
    yr = {}
    for k in ["Regime filter (GMM)", "Buy and hold", "200-day MA"]:
        n = run(strats[k], ret, COST_BPS).loc[FULL[0]:FULL[1]]["net"]
        yr[k] = (1 + n).groupby(n.index.year).prod() - 1
    pd.DataFrame(yr).to_csv(TAB / "calendar_year_returns.csv", float_format="%.4f")

    # 5. crash episodes: the five deepest buy-and-hold drawdowns since 2017 --------
    bh = run(strats["Buy and hold"], ret, 0).loc[FULL[0]:FULL[1]]["net"]
    eq = (1 + bh).cumprod()
    dd = eq / eq.cummax() - 1
    episodes, used = [], pd.Series(False, index=dd.index)
    for _ in range(5):
        trough = dd[~used].idxmin()
        peak = eq.loc[:trough].idxmax()
        rec = eq.loc[trough:][eq.loc[trough:] >= eq.loc[peak]]
        end = rec.index[0] if len(rec) else dd.index[-1]
        used.loc[peak:end] = True
        row = {"peak": peak.date(), "trough": trough.date()}
        for k in ["Regime filter (GMM)", "Buy and hold", "200-day MA"]:
            n = run(strats[k], ret, COST_BPS)["net"].loc[peak + pd.Timedelta(days=1):trough]
            row[k] = (1 + n).prod() - 1
        episodes.append(row)
    pd.DataFrame(episodes).sort_values("peak").to_csv(TAB / "crash_episodes.csv", index=False, float_format="%.4f")

    # 6. sensitivity: each K and seed alone, and quarterly refits -----------------
    rows = []
    for (k, s), (w, _) in sorted(parts.items()):
        for tag, per in [("dev", DEV), ("test", TEST)]:
            m = metrics(run(w.loc[START:], ret, COST_BPS).loc[per[0]:per[1]])
            rows.append({"model": f"K={k}, seed={s}", "period": tag, "Sharpe": m["Sharpe"], "Max drawdown": m["Max drawdown"], "CAGR": m["CAGR"]})
    w90, _ = regime_committee(f, every=90)
    for tag, per in [("dev", DEV), ("test", TEST)]:
        m = metrics(run(w90.loc[START:], ret, COST_BPS).loc[per[0]:per[1]])
        rows.append({"model": "committee, refit every 90 days", "period": tag, "Sharpe": m["Sharpe"], "Max drawdown": m["Max drawdown"], "CAGR": m["CAGR"]})
    pd.DataFrame(rows).to_csv(TAB / "sensitivity.csv", index=False, float_format="%.4f")

    # 6b. trailing stop-loss grid: thresholds chosen on 2017-2019, every setting reported on the test period
    rows = []
    for st in (0.10, 0.15, 0.20, 0.25, 0.30):
        for re_ in (0.10, 0.20, 0.30):
            w_sl = trailing_stop(f, px["Close"], st, re_, START)
            for tag, per in [("dev", DEV), ("test", TEST)]:
                m = metrics(run(w_sl, ret, COST_BPS).loc[per[0]:per[1]])
                rows.append({"stop": st, "re-entry": re_, "period": tag, "Sharpe": m["Sharpe"],
                             "Max drawdown": m["Max drawdown"], "CAGR": m["CAGR"], "Turnover / yr": m["Turnover / yr"]})
    pd.DataFrame(rows).to_csv(TAB / "stop_loss_grid.csv", index=False, float_format="%.4f")

    # 7. regime interpretation (K=3, seed 0, regime ranked 0 = calmest) -------------
    states = parts[(3, 0)][1]
    desc = f.loc[states.index, list(REGIME_FEATURES)].assign(next_day_ret=ret.shift(-1).loc[states.index])
    desc = desc.groupby(states.values).agg(["mean"]).droplevel(1, axis=1)
    desc["share of days"] = states.value_counts(normalize=True).sort_index()
    desc["exposure"] = pd.Series(w_reg.reindex(states.index).values, index=states.index).groupby(states.values).mean()
    desc.index.name = "regime (0 = lowest vol)"
    desc.to_csv(TAB / "regime_profile_k3.csv", float_format="%.4f")

    # 8. figures --------------------------------------------------------------------
    nets = {k: run(v, ret, COST_BPS)["net"] for k, v in strats.items()}
    plots.equity_and_drawdown(nets, ["Regime filter (GMM)", "Buy and hold", "200-day MA"], TEST, FIG / "fig1_equity_drawdown_test.png")
    plots.price_exposure(px["Close"], w_reg, FULL, FIG / "fig2_price_exposure.png")
    plots.risk_return(table(strats, ret, TEST), FIG / "fig3_risk_return_test.png")
    print("\ndone: results/tables and results/figures written")


if __name__ == "__main__":
    main()
