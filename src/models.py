"""Walk-forward models that turn the market state into a BTC exposure in [0, 1].

All models are refit on an expanding window at fixed dates (every `refit_every` days).
Between two refits the last fitted model is applied, day by day, to new observations.
A model fitted at date T only ever sees rows dated T or earlier, and when its labels
look forward (supervised model) rows whose label is not yet known at T are dropped
(the "embargo"), so there is no look-ahead.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import REGIME_FEATURES, SUPERVISED_FEATURES


def refit_dates(index: pd.DatetimeIndex, start: str, every: int) -> list:
    days = index[index >= pd.Timestamp(start)]
    return list(days[::every])


def _walk_forward(feat: pd.DataFrame, start: str, every: int, fit, predict) -> pd.Series:
    """Generic expanding-window loop. `fit(train_df, T)` returns a model, `predict(model, df)` exposures."""
    dates = refit_dates(feat.index, start, every)
    out = []
    for i, T in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else feat.index[-1] + pd.Timedelta(days=1)
        model = fit(feat.loc[:T], T)
        block = feat.loc[(feat.index >= T) & (feat.index < end)]
        out.append(pd.Series(predict(model, block), index=block.index))
    return pd.concat(out).clip(0, 1)


# ---------------------------------------------------------------- regime model (unsupervised)
@dataclass
class RegimeConfig:
    k: int = 3                     # number of regimes
    mapping: str = "bear"          # "bear": cash in the deepest-drawdown regime (final model); "sharpe", "vol", "ret": alternatives tried on 2017-2019
    features: tuple = tuple(REGIME_FEATURES)
    seed: int = 0
    n_init: int = 10


def regime_exposure(feat: pd.DataFrame, start: str, every: int = 30,
                    cfg: RegimeConfig = RegimeConfig(), return_states: bool = False):
    """Gaussian mixture on standardised state features; exposure = probability-weighted regime allocation."""
    cols = list(cfg.features)
    states = {}

    def fit(train, T):
        sc = StandardScaler().fit(train[cols])
        X = sc.transform(train[cols])
        gm = GaussianMixture(cfg.k, covariance_type="full", n_init=cfg.n_init, random_state=cfg.seed).fit(X)
        lab = gm.predict(X)
        stats = train.assign(_lab=lab).groupby("_lab").mean().reindex(range(cfg.k))
        if cfg.mapping == "bear":
            # the regime furthest below its 6-month high (deepest drawdown) is the bear regime -> cash
            alloc = np.ones(cfg.k)
            alloc[int(stats["dd_180"].idxmin())] = 0.0
        elif cfg.mapping == "sharpe":
            # hold only regimes whose same-day returns were positive on average in the past
            alloc = (stats["ret"].fillna(0).values > 0).astype(float)
        elif cfg.mapping == "vol":
            # order regimes by their average realised volatility; the most volatile one -> cash
            mv = pd.Series(train["vol_30"].values).groupby(lab).mean().reindex(range(cfg.k))
            alloc = np.ones(cfg.k)
            alloc[int(mv.idxmax())] = 0.0
        else:
            # next-day return of each training day; the last day's is not known at T, so it is dropped
            nxt = train["ret"].shift(-1).values
            mr = pd.Series(nxt[:-1]).groupby(lab[:-1]).mean().reindex(range(cfg.k)).fillna(0)
            alloc = (mr.values > 0).astype(float)
        order = np.argsort(pd.Series(train["vol_30"].values).groupby(lab).mean().reindex(range(cfg.k)).fillna(0).values)
        return sc, gm, alloc, order

    def predict(model, block):
        sc, gm, alloc, order = model
        p = gm.predict_proba(sc.transform(block[cols]))
        # regime id ranked by volatility (0 = calmest) so labels are comparable across refits
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        for d, lab in zip(block.index, p.argmax(1)):
            states[d] = rank[lab]
        return p @ alloc

    w = _walk_forward(feat, start, every, fit, predict)
    if return_states:
        return w, pd.Series(states).sort_index()
    return w


# ---------------------------------------------------------------- supervised benchmark
def xgb_exposure(feat: pd.DataFrame, start: str, every: int = 30, horizon: int = 14,
                 seed: int = 0) -> pd.Series:
    """XGBoost classifier: P(next `horizon`-day return > 0); hold BTC when it exceeds 0.5."""
    cols = SUPERVISED_FEATURES
    fwd = feat["ret"][::-1].rolling(horizon).sum()[::-1].shift(-1)   # sum of returns t+1 .. t+horizon
    y = (fwd > 0).astype(float).where(fwd.notna())

    def fit(train, T):
        tr = train.iloc[:-horizon]               # embargo: labels of the last `horizon` days are unknown at T
        yy = y.loc[tr.index]
        m = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
                          random_state=seed, n_jobs=4, verbosity=0)
        m.fit(tr[cols], yy)
        return m

    def predict(model, block):
        return (model.predict_proba(block[cols])[:, 1] > 0.5).astype(float)

    return _walk_forward(feat, start, every, fit, predict)


# ---------------------------------------------------------------- simple rule benchmarks
def buy_hold(feat):
    return pd.Series(1.0, index=feat.index)


def ma200(feat):
    """Classic trend rule: hold BTC when the price is above its 200-day moving average."""
    return (feat["ma200_gap"] > 0).astype(float)


def vol_target(feat, target=0.5):
    """Volatility targeting (Moreira & Muir 2017 style), no leverage: exposure = min(1, target / 30d vol)."""
    return (target / feat["vol_30"]).clip(upper=1.0)


def vol_threshold(feat, q=0.8, min_obs=365):
    """Simple rule twin of the regime model: cash when 30d vol exceeds its own past 80th percentile."""
    thr = feat["vol_30"].expanding(min_obs).quantile(q)
    return (feat["vol_30"] <= thr).astype(float).where(thr.notna(), 1.0)


def trailing_stop(feat, close, stop=0.10, reentry=0.30, start="2017-01-01"):
    """Trailing stop-loss benchmark: sell when the close falls `stop` below its peak since entry;
    buy back when it rises `reentry` above its low since exit. Decided at the close, like every rule."""
    c = close.reindex(feat.index).loc[start:]
    w, inpos, peak, low = [], True, c.iloc[0], None
    for p in c.values:
        if inpos:
            peak = max(peak, p)
            if p <= peak * (1 - stop):
                inpos, low = False, p
        else:
            low = min(low, p)
            if p >= low * (1 + reentry):
                inpos, peak = True, p
        w.append(1.0 if inpos else 0.0)
    return pd.Series(w, index=c.index)
