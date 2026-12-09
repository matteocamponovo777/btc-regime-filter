"""Look-ahead test: scramble every price after a cut-off date and check that no position
before the cut-off changes. If a model used future data, earlier positions would move.

    python tests/test_no_lookahead.py      # ~1 minute
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from backtest import run
from features import load_prices, make_features
from models import RegimeConfig, ma200, regime_exposure, trailing_stop, vol_target, vol_threshold, xgb_exposure

CUT = pd.Timestamp("2021-06-15")


def main():
    px = load_prices()
    px2 = px.copy()
    later = px2.index > CUT
    shock = np.exp(np.random.default_rng(0).normal(0, 0.05, later.sum()))
    px2.loc[later, ["Open", "High", "Low", "Close"]] = px2.loc[later, ["Open", "High", "Low", "Close"]].mul(shock, axis=0)
    f1, f2 = make_features(px), make_features(px2)
    end = "2022-06-30"
    checks = {
        "features": (f1.loc[:CUT] - f2.loc[:CUT]).abs().max().max(),
        "regime model": (regime_exposure(f1.loc[:end], "2017-01-01", 30, RegimeConfig(k=3, n_init=2))
                         - regime_exposure(f2.loc[:end], "2017-01-01", 30, RegimeConfig(k=3, n_init=2))).loc[:CUT].abs().max(),
        "XGBoost (embargo)": (xgb_exposure(f1.loc[:end], "2017-01-01") - xgb_exposure(f2.loc[:end], "2017-01-01")).loc[:CUT].abs().max(),
        "200-day MA": (ma200(f1) - ma200(f2)).loc[:CUT].abs().max(),
        "vol targeting": (vol_target(f1) - vol_target(f2)).loc[:CUT].abs().max(),
        "vol threshold": (vol_threshold(f1) - vol_threshold(f2)).loc[:CUT].abs().max(),
        "stop-loss": (trailing_stop(f1, px["Close"]) - trailing_stop(f2, px2["Close"])).loc[:CUT].abs().max(),
    }
    for k, v in checks.items():
        print(f"{k:20s} max change before cut-off: {v:.2e}")
        assert v < 1e-12, f"look-ahead detected in {k}"
    # timing: a position taken at the close of day t must earn the return of day t+1, not day t
    w = pd.Series(0.0, index=f1.index)
    d = f1.index[1000]
    w.loc[d] = 1.0
    bt = run(w, f1["ret"], cost_bps=0)
    nxt = f1.index[1001]
    assert abs(bt.loc[nxt, "gross"] - np.expm1(f1.loc[nxt, "ret"])) < 1e-12 and bt.loc[d, "gross"] == 0
    print("timing: position at close t earns day t+1 return - OK")
    print("ALL LOOK-AHEAD CHECKS PASSED")


if __name__ == "__main__":
    main()
