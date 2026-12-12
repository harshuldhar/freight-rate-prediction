"""Out-of-time backtesting.

The scoring window (Nov-Dec) is the 2nd and 3rd month of a quarter whose 1st month
(Oct) is the last month of training. The folds reproduce exactly that geometry:

    fold  train                test
    Q2    Jan 1 - Apr 30       May - Jun   (2nd + quarter-end month)
    Q3    Jan 1 - Jul 31       Aug - Sep   (2nd + quarter-end month)
    Q4*   Jan 1 - Sep 30       Oct         (new-quarter month; stress test of drift)

Splitting at random would leak the calendar (same days on both sides) and grossly
overstate accuracy on a future window, so it is not used for model selection.

"Clean labels" in a test fold are decided by that fold's own model (trained on the
past only): a label more than 0.30 in log space (x1.35 / x0.74) from its prediction is
treated as a corruption. Clean errors sit within ~0.12 and corruptions beyond ~0.7, so
the subset is not sensitive to the cut and no test label informs its own selection
beyond that check.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .model import OUTLIER_LOG_THRESHOLD

FOLDS = {
    "Q2 (May-Jun)": ("2025-05-01", "2025-07-01"),
    "Q3 (Aug-Sep)": ("2025-08-01", "2025-10-01"),
    "Q4 (Oct)": ("2025-10-01", "2025-11-01"),
}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(ape) * 100),
        "MdAPE": float(np.median(ape) * 100),
        "bias%": float(np.median(y_pred / y_true - 1) * 100),  # median signed error
        "logSD%": float(np.std(np.log(y_pred / y_true)) * 100),
    }


def backtest(make_model, df: pd.DataFrame, clean_mask=None, folds=FOLDS, verbose=False) -> pd.DataFrame:
    """make_model() -> unfitted model with fit(df)/predict(df). Returns metrics per fold.

    clean_mask is accepted for backward compatibility and ignored: the clean subset is
    decided per fold from the fold's own (past-only) model, see the module docstring.
    """
    rows = []
    for i, (name, (start, end)) in enumerate(folds.items(), start=1):
        t0 = time.time()
        if verbose:
            print(f"      fold {i}/{len(folds)} {name}: training ...", flush=True)
        tr = df["date"] < start
        te = (df["date"] >= start) & (df["date"] < end)
        model = make_model().fit(df.loc[tr])
        pred = model.predict(df.loc[te])
        y = df.loc[te, "posted_rate"].to_numpy()
        clean = np.abs(np.log(y / pred)) < OUTLIER_LOG_THRESHOLD
        rows.append({"fold": name, "subset": "all", "n": len(y), **metrics(y, pred)})
        rows.append({"fold": name, "subset": "clean labels", "n": int(clean.sum()),
                     **metrics(y[clean], pred[clean])})
        if verbose:
            print(f"      fold {i}/{len(folds)} {name}: clean MAPE {rows[-1]['MAPE']:.2f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)
