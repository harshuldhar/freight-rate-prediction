"""Feature engineering.

Cross-sectional features only (what a load *is*): geography, distance, equipment,
weight, market level. Time effects are handled by the separate calendar component
(calendar.py) because tree models cannot extrapolate trends into an unseen window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """city -> (lat, lon) from every table that carries coordinates."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            parts.append(
                f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            )
    return pd.concat(parts).groupby("city")[["lat", "lon"]].median()


def attach_coordinates(df: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """Fill coordinates for rows that only name cities (e.g. the December chart inputs)."""
    out = df.copy()
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            col = f"{side}_{axis}"
            mapped = out[side].map(coords[axis])
            out[col] = out[col].fillna(mapped) if col in out else mapped
    missing = out[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"no coordinates for cities: {set(out.loc[missing, 'pickup']) | set(out.loc[missing, 'delivery'])}")
    return out


def _haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


NUMERIC_FEATURES = [
    "log_distance",
    "log_crow",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "d_lat",
    "d_lon",
    "weight",
    "weight_na",
]
# Market features are deliberately NOT given to the trees: the daily market index is
# one value per date, so trees would use it to memorise dates (see calendar.py).
MARKET_FEATURES = ["log_day_mi", "mi_dev", "mi_na"]
CATEGORICAL_FEATURES = ["equipment"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build(df: pd.DataFrame, include_market: bool = False) -> pd.DataFrame:
    unknown = set(df["equipment"].unique()) - set(EQUIPMENT)
    if unknown:  # would otherwise become NaN and be predicted silently
        raise ValueError(f"unknown equipment values: {sorted(unknown)}")
    X = pd.DataFrame(index=df.index)
    crow = _haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["log_distance"] = np.log(df["distance"])
    X["log_crow"] = np.log1p(crow)
    X["circuity"] = df["distance"] / (crow + 1.0)
    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[c] = df[c]
    X["d_lat"] = df.delivery_lat - df.pickup_lat
    X["d_lon"] = df.delivery_lon - df.pickup_lon
    X["weight"] = df["weight"]
    X["weight_na"] = df["weight_na"]
    X["log_day_mi"] = np.log(df["day_mi"])
    X["mi_dev"] = df["market_index"] - df["day_mi"]
    X["mi_na"] = df["mi_na"]
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    return X[FEATURES + (MARKET_FEATURES if include_market else [])]
