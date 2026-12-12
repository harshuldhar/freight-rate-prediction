"""End-to-end: backtest -> fit on all labelled data -> write both prediction files.

    python run.py                 # backtest + fit + predict
    python run.py --skip-backtest # just fit + predict
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from . import data, features
from .evaluate import backtest
from .model import HybridModel

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = data.ROOT
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
FINAL_SEEDS = (0, 1, 2, 3, 4)


def prepare():
    train_raw = data.load(data.TRAIN_PATH)
    valid_raw = data.load(data.VALID_PATH)
    day_mi = data.daily_market_index(train_raw, valid_raw)
    coords = features.city_coordinates(train_raw, valid_raw)
    return data.clean(train_raw, day_mi), data.clean(valid_raw, day_mi), day_mi, coords


def december_frame(day_mi: pd.Series, coords: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(data.DECEMBER_PATH)
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = features.attach_coordinates(frame, coords)
    frame = data.clean(frame, day_mi)
    frame["mi_na"] = 0  # a "typical" load at that day's market level, not a missing value
    return raw, frame


def run(skip_backtest: bool = False) -> None:
    t0 = time.time()
    REPORTS.mkdir(exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)
    train, valid, day_mi, coords = prepare()
    print(f"train {train.shape}, validation {valid.shape}", flush=True)

    if not skip_backtest:
        print("[1/3] out-of-time backtest: 3 folds, each fits the full model (~5 min) ...", flush=True)
        bt = backtest(lambda: HybridModel(), train, verbose=True)
        bt.to_csv(REPORTS / "backtest_metrics.csv", index=False)
        print(bt.round(3).to_string(index=False), flush=True)

    print("[2/3] fitting the final model on all of Jan-Oct (~1.5 min) ...", flush=True)
    t_fit = time.time()
    model = HybridModel(seeds=FINAL_SEEDS).fit(train)
    print(f"      done in {time.time() - t_fit:.0f}s", flush=True)
    print(f"label outliers removed: {int(model.outliers_.sum())} ({model.outliers_.mean():.2%})")
    print("time/market coefficients:", model.time_.coef_.round(4).to_dict())
    with open(ARTIFACTS / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)

    print("[3/3] writing predictions ...", flush=True)
    # validation predictions, in template order
    template = pd.read_csv(data.TEMPLATE_PATH)
    pred = pd.Series(model.predict(valid), index=valid["load_id"])
    out = pd.DataFrame({"load_id": template["load_id"], "predicted_rate": template["load_id"].map(pred).round(2)})
    assert len(out) == 12_000 and out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    out.to_csv(PREDICTIONS_PATH, index=False)
    print(f"wrote {PREDICTIONS_PATH.name}: {len(out):,} rows, "
          f"median {out.predicted_rate.median():.0f}, range {out.predicted_rate.min():.0f}-{out.predicted_rate.max():.0f}")

    # December chart inputs: fill predicted_rate in place, keep the original 7 columns
    raw, dec = december_frame(day_mi, coords)
    raw["predicted_rate"] = np.round(model.predict(dec), 2)
    raw.to_csv(data.DECEMBER_PATH, index=False)
    print(f"filled {data.DECEMBER_PATH.name}: {raw.predicted_rate.min():.0f}-{raw.predicted_rate.max():.0f}")

    summary = {
        "n_train": len(train),
        "n_outliers_removed": int(model.outliers_.sum()),
        "coefficients": model.time_.coef_.round(5).to_dict(),
        "december": raw[["date", "predicted_rate"]].to_dict("records"),
        "runtime_s": round(time.time() - t0, 1),
    }
    (REPORTS / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"done in {summary['runtime_s']}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-backtest", action="store_true")
    run(parser.parse_args().skip_backtest)


if __name__ == "__main__":
    main()
