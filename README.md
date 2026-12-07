# Sales Forecasting

[![tests](https://github.com/aravind169/sales-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/aravind169/sales-forecasting/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Forecasting **13 weeks of weekly revenue** for a fictional chain of Adelaide drinks kiosks. It compares a **seasonal-naive baseline**, **ETS (Holt-Winters)** and **gradient boosting**, with and without **real weather data**, using **rolling-origin backtests** scored on MAPE and RMSE.

> **Data:** revenue is **synthetic** (seeded): trend, a southern-hemisphere summer peak, a Christmas spike and noise. Part of it is driven by **real Adelaide weather**: weekly average max temperature, hot days (≥ 35°C) and rainfall for 2021–2025 from the [Open-Meteo historical weather API](https://open-meteo.com) (CC BY 4.0), committed as a snapshot in [`data/reference/`](data/reference/adelaide_weather_weekly.csv).

![Weekly revenue and Adelaide temperature](images/history.png)

---

## Results

Six expanding-window folds, each forecasting 13 weeks ahead, covering the last 78 weeks (July 2024 to December 2025):

| Model | MAPE (%) | MAPE std | RMSE ($) | RMSE vs naive |
| --- | --- | --- | --- | --- |
| **Gradient boosting + weather** | **3.56** | 1.04 | **2,195** | **−56.2%** |
| ETS (Holt-Winters) | 5.38 | 1.40 | 3,375 | −32.6% |
| Gradient boosting (calendar only) | 5.83 | 1.84 | 3,548 | −29.2% |
| Seasonal naive (baseline) | 7.66 | 2.42 | 5,009 | 0.0% |

![Backtest error by model](images/backtest_errors.png)

![Backtest forecasts](images/backtest_forecasts.png)

**What the results say**

- **Every model beats the baseline on average.** Without weather, ETS and calendar-only boosting are close: each captures trend, seasonality and Christmas about equally well.
- **Weather is worth about 2 MAPE points.** It explains the week-to-week swings that pure time-series models treat as noise.
- **Rankings aren't universal.** In fold 5 (Jul–Sep 2025) the seasonal naive (4.7%) beat both ETS (7.3%) and calendar boosting (7.6%). This is why the comparison uses six folds rather than one split.
- **Honest caveat:** the weather model is backtested with the *actual* weather of the forecast weeks. In production that would be a weather forecast (reliable for about a week) or seasonal climatology, so its 3.6% is an upper bound on what weather can add.

MAPE per fold:

| Fold | Test weeks starting | Seasonal naive | ETS | Gradient boosting | GB + weather |
| --- | --- | --- | --- | --- | --- |
| 1 | 2024-07-01 | 7.22 | 4.81 | 4.43 | 2.19 |
| 2 | 2024-09-30 | 12.07 | 6.67 | 8.63 | 3.24 |
| 3 | 2024-12-30 | 7.64 | 3.75 | 4.06 | 3.04 |
| 4 | 2025-03-31 | 7.63 | 5.62 | 5.14 | 5.03 |
| 5 | 2025-06-30 | 4.73 | 7.26 | 7.58 | 4.53 |
| 6 | 2025-09-29 | 6.68 | 4.14 | 5.15 | 3.32 |

---

## Architecture

```mermaid
flowchart LR
    OM[Open-Meteo API<br/>Adelaide daily weather] -->|data.py<br/>weekly aggregation| W[(adelaide_weather_weekly.csv)]
    W --> G[generate_sales<br/>seeded synthetic revenue]
    G --> BT[backtest.py<br/>6 rolling origins × 13 weeks]
    M[models.py<br/>naive · ETS · GBM · GBM+weather] --> BT
    BT --> S[summarise<br/>MAPE · RMSE · vs baseline]
    S --> R[results/*.csv, *.md]
    S --> P[plots.py → images/*.png]
    BT --> NB[notebooks/sales_forecasting.ipynb]
```

### Design decisions

| Decision | Why |
| --- | --- |
| **One model interface: `(train, future) -> forecast`** | Every model plugs into the same backtest, so they are compared on identical folds. Adding a model is one function. |
| **Rolling-origin backtesting** | A single split can flatter a model. Six origins show both average error and how stable it is (the MAPE std). |
| **Seasonal naive as the baseline** | "Same week last year" is what a business would do without a model. Any model has to beat it to earn its complexity. |
| **Trend + gradient boosting hybrid** | Tree models can't extrapolate a trend. A linear trend handles level and growth, and boosting learns the residual from calendar and weather features. |
| **Damped trend in ETS** | Undamped trends over-project growth across a 13-week horizon. |
| **Logic in `src/`, story in the notebook** | The notebook only calls tested functions, and it is generated from `build_notebook.py` so diffs stay reviewable. |

---

## Tech stack

Python 3.13 · pandas · NumPy · **statsmodels** (Holt-Winters ETS) · **scikit-learn** (HistGradientBoostingRegressor, LinearRegression) · matplotlib · Jupyter (nbformat, nbconvert) · pytest · GitHub Actions · Open-Meteo API

## How to run

Requires Python 3.11+.

```bash
git clone https://github.com/aravind169/sales-forecasting.git
cd sales-forecasting
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                                   # 12 tests
PYTHONPATH=src python -m forecasting.run           # backtest -> results/ and images/
jupyter nbconvert --to notebook --execute --inplace notebooks/sales_forecasting.ipynb
```

On Windows PowerShell, use `$env:PYTHONPATH="src"; python -m forecasting.run`.

Optional: `PYTHONPATH=src python -m forecasting.data` re-downloads the weather snapshot.

```
src/forecasting/
    data.py        Open-Meteo extract + seeded synthetic sales
    models.py      seasonal naive, ETS, GBM, GBM + weather (shared interface)
    backtest.py    folds, MAPE, RMSE, rolling-origin backtest, summary
    plots.py       charts
    run.py         end-to-end: backtest -> results + charts
notebooks/         narrative notebook (executed in CI) + its builder
results/           backtest summary (CSV + Markdown)
images/            charts used in this README
```

## What the tests check

12 tests (`tests/test_forecasting.py`), run in CI. CI also runs the full backtest and executes the notebook end to end.

- **Data:** 260 complete weekly rows with `W-MON` frequency and no gaps. Generation is seeded and identical on every run, and revenue correlates positively with real temperature.
- **Metrics:** MAPE and RMSE match hand-calculated values.
- **No leakage:** folds train strictly before they test, test windows are contiguous and end at the last week, and a spy model proves no model ever sees future revenue.
- **Models:** seasonal naive returns exactly last year's values (and rejects horizons over 52 weeks), and every model returns one finite forecast per week.
- **Summary:** all models are ranked against the baseline, and the weather model beats the naive baseline.

---

## What I'd do next

- **Prediction intervals.** Use quantile loss for boosting or conformal prediction, so planners get a range, not just a point.
- **Weather forecasts, not actuals.** Train and backtest with archived forecasts (or climatology beyond day 7) to measure the real-world value of weather.
- **Hierarchical forecasting.** Forecast by kiosk and reconcile to the total (MinT), as a real chain would need.
- **More models.** Add SARIMAX with weather regressors and a global LightGBM across kiosks.
- **Serve it.** Write forecasts to a fact table and show forecast vs actual in Power BI with accuracy tracking.

---

## Author

**Aravind Sanjeevi**, Business Intelligence Developer, Adelaide · [LinkedIn](https://www.linkedin.com/in/aravind-sanjeevi)

Code licensed under the [MIT Licence](LICENSE). Weather data from [Open-Meteo](https://open-meteo.com), CC BY 4.0.
