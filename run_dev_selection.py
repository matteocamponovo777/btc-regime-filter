"""How the final regime specification was chosen, using the development period only.

    python run_dev_selection.py     # ~4 minutes

Data are cut at 2019-12-31 before any model is fitted, so this grid cannot see the test period.
Feature sets x number of regimes K x regime-to-position rule are compared on 2017-2019 Sharpe.
Writes results/tables/dev_selection_grid.csv (reported in the paper's annex).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from joblib import Parallel, delayed

from backtest import metrics, run
from features import load_prices, make_features
from models import RegimeConfig, regime_exposure

FEATURE_SETS = {
    "A: vol, 90d momentum, drawdown": ("vol_30", "mom_90", "dd_180"),
    "B: vol, 30d momentum, drawdown, vol ratio": ("vol_30", "mom_30", "dd_180", "vol_ratio"),
    "C: vol, drawdown": ("vol_30", "dd_180"),
    "D: B + downside vol + volume (6 features)": ("vol_30", "vol_ratio", "downvol_30", "mom_30", "dd_180", "vol_z"),
}
RULES = {"bear": "cash in deepest-drawdown regime", "sharpe": "hold regimes with positive past returns"}


def main():
    f = make_features(load_prices()).loc[:"2019-12-31"]          # development data only

    def one(fs, k, rule):
        w = regime_exposure(f, "2017-01-01", 30, RegimeConfig(k=k, mapping=rule, features=FEATURE_SETS[fs]))
        m = metrics(run(w, f["ret"], 10.0).loc["2017-01-01":"2019-12-31"])
        return {"features": fs, "K": k, "rule": RULES[rule], "Sharpe": m["Sharpe"], "Max drawdown": m["Max drawdown"], "CAGR": m["CAGR"]}

    rows = Parallel(n_jobs=-1)(delayed(one)(fs, k, r) for fs in FEATURE_SETS for k in (2, 3, 4) for r in RULES)
    out = pd.DataFrame(rows)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "tables" / "dev_selection_grid.csv", index=False, float_format="%.4f")
    print(out.groupby(["features", "rule"])["Sharpe"].mean().unstack().round(3))
    print(out.sort_values("Sharpe", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
