"""Fast unit tests (no model training) + output-contract checks when outputs exist.

    python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freight import data, features  # noqa: E402
from freight.calendar import TimeMarketModel, calendar_design  # noqa: E402


def _toy():
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-03-01", "2025-03-31", "2025-04-01", "2025-04-02"]),
        "pickup": ["A", "B", "A", "B"], "delivery": ["B", "A", "B", "A"],
        "pickup_lat": [30.0, 35.0, 30.0, 35.0], "pickup_lon": [-90.0, -85.0, -90.0, -85.0],
        "delivery_lat": [35.0, 30.0, 35.0, 30.0], "delivery_lon": [-85.0, -90.0, -85.0, -90.0],
        "distance": [500.0, 520.0, 510.0, 505.0], "equipment": ["Dry Van", "Reefer", "Flatbed", "Dry Van"],
        "weight": [-30000.0, np.nan, 20000.0, 47500.0], "market_index": [1.0, np.nan, 1.1, 0.9],
        "quote_signal": [2.0, 2.1, 1.9, 2.0],
    })


def test_clean_fixes_quality_issues():
    df = _toy()
    out = data.clean(df, data.daily_market_index(df))
    assert (out.weight > 0).all()
    assert out.loc[0, "weight"] == 30000 and out.loc[0, "weight_neg"] == 1
    assert out.loc[1, "weight"] == data.WEIGHT_FILL and out.loc[1, "weight_na"] == 1
    assert out.loc[1, "mi_na"] == 1 and out.market_index.notna().all()
    assert "quote_signal" not in out


def test_calendar_ramp_only_in_quarter_end_months():
    X = calendar_design(pd.to_datetime(["2025-03-01", "2025-03-31", "2025-04-15", "2025-12-31"]))
    assert X.qend.tolist() == [1, 1, 0, 1]
    assert X.qend_ramp.tolist() == [0.0, 1.0, 0.0, 1.0]


def test_time_model_recovers_known_ramp():
    days = pd.date_range("2025-01-01", "2025-10-31")
    equipment = np.resize(features.EQUIPMENT, len(days))
    df = pd.DataFrame({"date": days, "day_mi": 1.0, "market_index": 1.0, "mi_na": 0, "equipment": equipment})
    X = calendar_design(days)
    flatbed = (equipment == "Flatbed").astype(float)
    truth = 0.006 * X.trend + 0.025 * X.qend_ramp + 0.05 * X.qend_ramp * flatbed
    m = TimeMarketModel().fit(df, truth.to_numpy())  # production ridge
    assert m.coef_["qend_ramp"] == pytest.approx(0.025, abs=1e-3)
    assert m.coef_["qend_ramp_Flatbed"] == pytest.approx(0.05, abs=1e-3)
    assert m.coef_["qend_ramp_Reefer"] == pytest.approx(0.0, abs=1e-3)
    assert m.coef_["trend"] == pytest.approx(0.006, abs=1e-4)


def test_features_have_no_date_information():
    df = _toy()
    X = features.build(data.clean(df, data.daily_market_index(df)))
    assert not {"date", "log_day_mi", "t", "month"} & set(X.columns)


def test_unknown_equipment_raises():
    df = _toy().assign(equipment=["Dry van", "Reefer", "Flatbed", "Dry Van"])
    with pytest.raises(ValueError, match="unknown equipment"):
        features.build(data.clean(df, data.daily_market_index(df)))


def _synthetic_loads(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    cities = {"A": (30.0, -90.0), "B": (35.0, -85.0), "C": (40.0, -100.0), "D": (33.0, -112.0)}
    names = list(cities)
    pu = rng.choice(names, n)
    de = np.array([rng.choice([c for c in names if c != p]) for p in pu])
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    eq = rng.choice(features.EQUIPMENT, n)
    dist = rng.uniform(100, 2000, n)
    mi = 1 + 0.1 * np.sin(np.arange(n))
    rate = dist * 2.0 * dist ** -0.1 * mi ** 0.15 * np.where(eq == "Reefer", 1.12, 1.0) * np.exp(rng.normal(0, 0.01, n))
    return pd.DataFrame({
        "load_id": [f"X{i}" for i in range(n)], "pickup": pu, "delivery": de,
        "pickup_lat": [cities[c][0] for c in pu], "pickup_lon": [cities[c][1] for c in pu],
        "delivery_lat": [cities[c][0] for c in de], "delivery_lon": [cities[c][1] for c in de],
        "distance": dist, "equipment": eq, "weight": rng.uniform(5000, 45000, n), "date": dates,
        "market_index": mi, "quote_signal": 2.0, "posted_rate": rate,
    })


def test_model_fit_predict_smoke():
    from freight.model import HybridModel

    raw = _synthetic_loads()
    df = data.clean(raw, data.daily_market_index(raw))
    m = HybridModel(gbm_params=dict(n_estimators=50, verbose=-1), seeds=(0,), n_backfit=2,
                    catboost_weight=0.0).fit(df)
    pred = m.predict(df)
    assert np.isfinite(pred).all() and (pred > 0).all()
    assert np.median(np.abs(pred / df.posted_rate - 1)) < 0.05
    shuffled = df.sample(frac=1.0, random_state=1)  # row order must not matter
    np.testing.assert_allclose(m.predict(shuffled), pd.Series(pred, index=df.index).loc[shuffled.index])


def test_attach_coordinates_for_name_only_rows():
    df = _toy()
    coords = features.city_coordinates(df)
    rows = features.attach_coordinates(pd.DataFrame({"pickup": ["A"], "delivery": ["B"]}), coords)
    assert rows.loc[0, "pickup_lat"] == 30.0 and rows.loc[0, "delivery_lon"] == -85.0


@pytest.mark.skipif(not ((ROOT / "validation_predictions.csv").exists() and data.TEMPLATE_PATH.exists()),
                    reason="needs the assessment data and a pipeline run")
def test_submission_contract():
    sub = pd.read_csv(ROOT / "validation_predictions.csv")
    template = pd.read_csv(data.TEMPLATE_PATH)
    assert list(sub.columns) == ["load_id", "predicted_rate"]
    assert sub.load_id.tolist() == template.load_id.tolist()
    assert (sub.predicted_rate > 0).all() and sub.predicted_rate.notna().all()
    dec = pd.read_csv(data.DECEMBER_PATH)
    assert list(dec.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert dec.date.tolist() == [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-12-01", "2025-12-31")]
    assert np.isfinite(dec.predicted_rate).all() and (dec.predicted_rate > 0).all()
