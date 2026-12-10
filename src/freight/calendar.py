"""Time & market component of log(rate per mile).

After removing what the cross-sectional model explains, the daily mean residual shows
two clean, repeatable calendar effects (reports/figures/calendar_effect.png):

  1. a slow upward drift (~+0.6% per month), and
  2. a quarter-end ramp: in the 3rd month of every quarter (Mar, Jun, Sep) rates climb
     roughly linearly into month end, then reset when the next quarter starts. The ramp
     size depends on equipment (~2.5% Dry Van, ~5% Reefer, ~8% Flatbed) and is stable
     across all three observed quarter-ends.

Trees cannot extrapolate either effect into an unseen window, and any per-day feature
(the daily market index is one value per date) lets them memorise dates in-sample
instead. So everything that varies with the date lives here, in one linear model:

    g(load) = a + b*t + q_offset[quarter] + is_q_end_month*(r0 + r1[equipment]*month_progress)
              + beta*log(day_market_index) + gamma*(load_mi - day_mi) + delta*mi_missing

q_offset is ridge-shrunk toward 0, so a quarter with data (Q4 has October) gets its
own level while an unseen quarter falls back to the pure trend.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ORIGIN = pd.Timestamp("2025-01-01")
QUARTER_COLS = ["q1", "q2", "q3", "q4"]
RAMP_EQUIPMENT = ("Flatbed", "Reefer")


def calendar_design(dates) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    q_end = (dates.month % 3 == 0).astype(float)
    progress = (dates.day - 1) / (dates.days_in_month - 1)
    X = pd.DataFrame(
        {
            "intercept": 1.0,
            "trend": (dates - ORIGIN).days.to_numpy() / 30.0,  # per ~month
            "qend": q_end,
            "qend_ramp": q_end * progress,
        }
    )
    for q, col in enumerate(QUARTER_COLS, start=1):
        X[col] = (dates.quarter == q).astype(float)
    return X


def design(df: pd.DataFrame, use_calendar: bool = True, dow: bool = False,
           smooth_mi: bool = False, equipment_ramp: bool = True) -> pd.DataFrame:
    X = calendar_design(df["date"]) if use_calendar else pd.DataFrame({"intercept": np.ones(len(df))})
    if use_calendar and equipment_ramp:  # equipment-specific ramp; Dry Van is the reference
        eq = df["equipment"].to_numpy()
        for e in RAMP_EQUIPMENT:
            X[f"qend_ramp_{e}"] = X["qend_ramp"].to_numpy() * (eq == e)
    if dow:
        wd = pd.DatetimeIndex(df["date"]).dayofweek
        for d in range(1, 7):
            X[f"dow{d}"] = (wd == d).astype(float)
    X["log_day_mi"] = np.log(df["day_mi"].to_numpy())
    if smooth_mi:
        X["log_mi_roll7"] = df["log_mi_roll7"].to_numpy()
        X["log_mi_roll28"] = df["log_mi_roll28"].to_numpy()
    X["mi_dev"] = (df["market_index"] - df["day_mi"]).to_numpy()
    X["mi_na"] = df["mi_na"].to_numpy(dtype=float)
    return X


@dataclass
class TimeMarketModel:
    ridge: float = 500.0  # penalty on per-quarter offsets (load-level weights)
    use_calendar: bool = True
    dow: bool = False
    smooth_mi: bool = False
    equipment_ramp: bool = True
    coef_: pd.Series = field(default=None, repr=False)

    def fit(self, df: pd.DataFrame, target: np.ndarray) -> "TimeMarketModel":
        X = design(df, self.use_calendar, self.dow, self.smooth_mi, self.equipment_ramp)
        A = X.to_numpy()
        penalty = np.diag([self.ridge if c in QUARTER_COLS else 1e-8 for c in X.columns])  # 1e-8: numerical jitter
        coef = np.linalg.solve(A.T @ A + penalty, A.T @ np.asarray(target))
        self.coef_ = pd.Series(coef, index=X.columns)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = design(df, self.use_calendar, self.dow, self.smooth_mi, self.equipment_ramp)
        return X.to_numpy() @ self.coef_.reindex(X.columns).fillna(0.0).to_numpy()
