# Freight Rate Prediction

Predicts `posted_rate` for 12,000 loads (Nov–Dec 2025) from 48,000 labelled loads (Jan–Oct 2025).

**Out-of-time backtest: 1.41% mean absolute percentage error (MAPE) and $34 MAE on clean labels. The median error over all rows is 1.22%, and bias is within ±0.8% in every fold.**
A naive LightGBM on all raw columns looks good on a random split and does much worse out-of-time
(see the report).

**Loom walkthrough:** _add link here_

| Deliverable | Path |
|---|---|
| Final predictions (`load_id,predicted_rate`) | [`validation_predictions.csv`](validation_predictions.csv) |
| December chart inputs (filled) | [`data/december_chart_inputs.csv`](data/december_chart_inputs.csv) |
| December chart from `score.py` | [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) |
| Report: validation, split approach, chart | [`reports/Freight_Rate_Report.pdf`](reports/Freight_Rate_Report.pdf) / [`.docx`](reports/Freight_Rate_Report.docx) |

## Run

Requires Python 3.13 (the pinned versions in `requirements.txt` are the ones the results were produced with).
The assessment data is not redistributed: copy the provided CSVs into `data/` first (see [`data/README.md`](data/README.md)).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

python run.py                     # backtest + final fit + both prediction files (~6 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python reports/make_report.py     # needs run.py first; figures, ablations, DOCX (+PDF with MS Word) (~15 min)
python -m pytest -q               # unit, smoke and output-contract tests
```

`python run.py --skip-backtest` only fits and predicts. Results are deterministic (fixed seeds).

## What the data showed, and what was done about it

1. **`quote_signal` is a trap.** It tracks the true rate per mile in Jan–Mar, Jun and Sep. It is **inverted**
   in Apr–May, Jul and Oct, and it is **pure noise** in Aug and in the whole Nov–Dec window (R² ≈ 0.00 against
   every load feature). A model that relies on it collapses out-of-time. → **Dropped.**
2. **677 labels (1.41%) are gross corruptions**: the rate is ×0.2–0.5 or ×2–5.5 its true value. No row falls
   between the clean noise and the corruptions, so they separate cleanly. → **Removed from training** with a
   robust L1-GBM residual filter.
3. **There is a structured calendar effect.** Rates drift up about 0.6% a month. In the last month of every
   quarter they also ramp up, then reset. The ramp depends on equipment: about 2.2% for Dry Van, 5.3% for
   Reefer and 7.9% for Flatbed, and it is stable across Mar, Jun and Sep. Trees cannot extrapolate this into
   Nov–Dec. → **Modelled explicitly** as a linear term. December is a quarter-end month.
4. **The daily mean of `market_index` is one value per date**, so trees given it can identify dates. → Market
   terms go in the linear part. The daily mean is pooled over the train and validation *features* (never
   labels). That is also how the December chart rows, which have no `market_index`, get their day's market level.
5. **Other fixes:**
   - Negative weights → absolute value.
   - Missing weight → median plus a flag.
   - Missing market index → that day's mean plus a flag.
   - 8 validation cities are absent from training (12% of loads); geography enters through coordinates, not
     city IDs. Holding training cities out showed a small, bounded loss.

## Model

```
log(rate / mile) = g(date, market, equipment)     +  f(load)
                   linear, extrapolable               LightGBM (3 seeds) + CatBoost, 50/50 blend
                   trend, quarter offsets,            distance, geography (coordinates),
                   quarter-end ramp per equipment,    equipment, weight; no date information
                   log daily market index
```

`g` and `f` are **backfitted**: they are fitted alternately, so each explains only what the other cannot. The final model is fitted on all
of Jan–Oct, so October sets Q4's level.

## Validation

The prediction window comes after the training data in time, so every choice was made on a **rolling-origin
backtest**. Two of the three folds have exactly the real layout: train to the end of a quarter's first
month, then predict its 2nd month and its quarter-end month. The third is a stress test.

| Fold | Train | Test | MAPE (clean) | MAE (clean) | MdAPE (all rows) | Bias |
|---|---|---|---|---|---|---|
| Q2 | Jan–Apr | May–Jun | 1.41% | $35 | 1.22% | −0.6% |
| Q3 | Jan–Jul | Aug–Sep | 1.38% | $33 | 1.20% | +0.5% |
| Q4 (stress) | Jan–Sep | Oct | 1.45% | $33 | 1.26% | −0.8% |

- **Clean labels:** a test label counts as clean if it is within ×1.35 / ×0.74 of the fold's past-only prediction.
- **All rows:** MAE and RMSE are dominated by the ~1.4% corrupted labels (`reports/backtest_metrics.csv`).
- **Alternatives:** every one tested is in the report's ablation table. Each changes one thing against the same
  reference, with per-fold results in `reports/ablations.json`.

## Layout

```
run.py                       entry point → src/freight/pipeline.py
src/freight/data.py          loading, cleaning, daily market index
src/freight/features.py      load-level (cross-sectional) features
src/freight/calendar.py      linear time & market component g
src/freight/model.py         outlier filter + backfitted hybrid model
src/freight/evaluate.py      metrics + out-of-time backtest folds
reports/make_report.py       evidence figures, ablations, DOCX/PDF report
tests/                       unit, smoke and output-contract tests
score.py                     provided scorer (unchanged)
```
