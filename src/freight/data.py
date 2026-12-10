"""Loading and cleaning.

Data-quality issues handled here (see reports/ for the evidence):
  * weight: ~0.6% negative (sign error -> abs), ~0.6% missing (median impute + flag)
  * market_index: ~0.8% missing -> that day's mean market index (+ flag)
  * quote_signal: changes meaning over time (tracks rate/mile in Jan-Mar, Jun, Sep;
    inverted in Apr-May, Jul, Oct; pure noise in Aug and the whole Nov-Dec scoring
    window) -> dropped entirely
  * posted_rate: ~1.4% gross label corruptions (x0.2-0.4 or x2-5.5) -> removed from
    training by a robust residual filter in model.py, never used as targets
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

TRAIN_PATH = DATA / "train_test.csv"
VALID_PATH = DATA / "validation.csv"
TEMPLATE_PATH = DATA / "validation_predictions_template.csv"
DECEMBER_PATH = DATA / "december_chart_inputs.csv"

TARGET = "posted_rate"
WEIGHT_FILL = 31_496.0  # training median of |weight|


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per calendar day, pooled over every feature table supplied.

    Uses features only (never labels), so pooling train + validation rows is legitimate;
    it gives the December chart rows (which carry no market_index) the market level of
    their day.
    """
    pooled = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return pooled.groupby("date")["market_index"].mean().rename("day_mi")


def clean(df: pd.DataFrame, day_mi: pd.Series) -> pd.DataFrame:
    out = df.copy()
    if "weight" not in out:
        out["weight"] = np.nan
    if "market_index" not in out:
        out["market_index"] = np.nan

    w = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_na"] = w.isna().astype(np.int8)
    out["weight_neg"] = (w < 0).astype(np.int8)
    out["weight"] = w.abs().fillna(WEIGHT_FILL)

    # complete daily calendar (interpolating any day no table covers), then smoothed
    # versions of the log market level for the time/market model
    outside = ~out["date"].between(day_mi.index.min(), day_mi.index.max())
    if outside.any():
        warnings.warn(f"{int(outside.sum())} rows dated outside the market-index history "
                      f"({day_mi.index.min().date()}..{day_mi.index.max().date()}); "
                      "their market level is carried forward from the nearest known day")
    days = pd.date_range(min(day_mi.index.min(), out["date"].min()), max(day_mi.index.max(), out["date"].max()))
    daily = day_mi.reindex(days).interpolate("time").ffill().bfill()
    log_daily = np.log(daily)
    out["day_mi"] = out["date"].map(daily)
    out["log_mi_roll7"] = out["date"].map(log_daily.rolling(7, min_periods=1).mean())
    out["log_mi_roll28"] = out["date"].map(log_daily.rolling(28, min_periods=1).mean())
    mi = pd.to_numeric(out["market_index"], errors="coerce")
    out["mi_na"] = mi.isna().astype(np.int8)
    out["market_index"] = mi.fillna(out["day_mi"])

    out = out.drop(columns=["quote_signal"], errors="ignore")
    return out
