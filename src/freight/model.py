"""Hybrid model: LightGBM (cross-sectional) + parametric calendar (time), backfitted.

Target is log(rate per mile): it is close to symmetric, makes equipment / market
effects multiplicative, and keeps short and long hauls on one scale.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features
from .calendar import TimeMarketModel

OUTLIER_LOG_THRESHOLD = 0.30  # clean residuals sit within ~0.12; corruptions beyond ~0.7

GBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    n_estimators=1500,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


def log_rpm(df: pd.DataFrame) -> np.ndarray:
    return np.log(df["posted_rate"].to_numpy() / df["distance"].to_numpy())


def flag_label_outliers(df: pd.DataFrame, threshold: float = OUTLIER_LOG_THRESHOLD) -> np.ndarray:
    """True for rows whose label is a gross corruption.

    A robust (L1) GBM with a coarse time feature is fit on all rows; corrupted labels
    are x0.2-0.4 or x2-5.5 off and separate cleanly from the ~3% noise of real rows.
    Two passes so the second fit is not pulled by the corruptions.
    """
    X = features.build(df, include_market=True).assign(t=(df["date"] - df["date"].min()).dt.days.to_numpy())
    y = log_rpm(df)
    keep = np.ones(len(df), dtype=bool)
    for _ in range(2):
        m = lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.05,
                              num_leaves=31, min_child_samples=50, verbose=-1)
        m.fit(X[keep], y[keep])
        keep = np.abs(y - m.predict(X)) < threshold
    return ~keep


CATBOOST_PARAMS = dict(iterations=2000, learning_rate=0.06, depth=6, verbose=0, allow_writing_files=False)


@dataclass
class HybridModel:
    """log(rate/mile) = g(date, market) [linear, calendar.py] + f(load) [GBM].

    The two parts are backfitted: f never sees anything date-specific, so it cannot
    absorb the calendar; g sees only date/market terms, so it stays extrapolable.
    In the final round f is a blend (in log space) of LightGBM seeds and, optionally,
    CatBoost: the two learn slightly different load structure and their errors
    partly cancel.
    """

    gbm_params: dict = field(default_factory=lambda: dict(GBM_PARAMS))
    use_calendar: bool = True
    calendar_ridge: float = 500.0
    dow: bool = False
    smooth_mi: bool = False
    equipment_ramp: bool = True
    include_market: bool = False  # ablation only: let the trees see the daily market index
    n_backfit: int = 4
    seeds: tuple = (0, 1, 2)
    catboost_weight: float = 0.5  # 0 disables CatBoost
    drop_outliers: bool = True

    def _features(self, df: pd.DataFrame) -> pd.DataFrame:
        return features.build(df, include_market=self.include_market)

    def fit(self, df: pd.DataFrame) -> "HybridModel":
        if self.drop_outliers:
            self.outliers_ = flag_label_outliers(df)
            df = df.loc[~self.outliers_]
        X = self._features(df)
        y = log_rpm(df)
        self.time_ = TimeMarketModel(ridge=self.calendar_ridge, use_calendar=self.use_calendar,
                                     dow=self.dow, smooth_mi=self.smooth_mi,
                                     equipment_ramp=self.equipment_ramp)
        self.catboost_ = None
        f = np.zeros(len(df))
        for it in range(self.n_backfit):
            last = it == self.n_backfit - 1
            g = self.time_.fit(df, y - f).predict(df)
            self.gbms_ = [
                lgb.LGBMRegressor(**self.gbm_params, random_state=s).fit(X, y - g)
                for s in (self.seeds if last else self.seeds[:1])
            ]
            if last and self.catboost_weight > 0:
                from catboost import CatBoostRegressor

                self.catboost_ = CatBoostRegressor(**CATBOOST_PARAMS, random_seed=self.seeds[0],
                                                   thread_count=-1)
                self.catboost_.fit(_for_catboost(X), y - g, cat_features=["equipment"])
            f = self._f(X)
        return self

    def _f(self, X: pd.DataFrame) -> np.ndarray:
        lgbm = np.mean([m.predict(X) for m in self.gbms_], axis=0)
        if self.catboost_ is None:
            return lgbm
        w = self.catboost_weight
        return (1 - w) * lgbm + w * self.catboost_.predict(_for_catboost(X))

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return self._f(self._features(df)) + self.time_.predict(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()


def _for_catboost(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(equipment=X["equipment"].astype(str))
