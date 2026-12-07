"""Create ``sales_forecasting.ipynb`` from source so the notebook stays reviewable in Git.

The notebook holds narrative and calls into ``src/forecasting``; logic lives in
the module, where it is tested. CI executes the notebook end to end.

Run: ``python notebooks/build_notebook.py``
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

CELLS: list[tuple[str, str]] = [
    ("md", """# Weekly sales forecasting: naive vs ETS vs gradient boosting

**Question:** how well can we forecast the next 13 weeks (one quarter) of weekly revenue for a chain of
Adelaide drinks kiosks, and does knowing the weather help?

- **Sales** are synthetic (seeded): trend, a southern-hemisphere summer peak, a Christmas spike, noise,
  and a dependence on temperature.
- **Weather** is real: weekly average maximum temperature, hot days (35°C or more) and rainfall for
  Adelaide from the Open-Meteo historical weather API (2021–2025).

All logic lives in `src/forecasting` (tested with pytest). This notebook tells the story."""),
    ("code", """import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import pandas as pd
from IPython.display import Markdown, display

from forecasting.backtest import make_folds, run_backtest, summarise
from forecasting.data import load_sales
from forecasting.plots import error_chart, forecast_chart, history_chart
from forecasting.run import to_markdown

pd.set_option("display.float_format", "{:,.2f}".format)"""),
    ("md", "## 1. The data\n260 weeks from January 2021 to December 2025."),
    ("code", """data = load_sales()
display(data.head())
data.describe()"""),
    ("code", "history_chart(data)"),
    ("md", """Revenue rises with temperature, which is why the weather is a candidate feature.
The correlation between weekly revenue and average max temperature:"""),
    ("code", "data[['revenue', 'avg_max_temp_c', 'hot_days', 'rain_mm']].corr().round(2)"),
    ("md", """## 2. Backtesting design
A single train/test split can flatter a model. Instead we use **rolling-origin (expanding window)
backtesting**: six forecast origins, each forecasting 13 weeks ahead, with every model refit on all
data before the origin. The test windows tile the last 78 weeks (about 18 months)."""),
    ("code", """folds = make_folds(data.index, n_folds=6, horizon=13)
pd.DataFrame([f.__dict__ for f in folds])"""),
    ("md", """## 3. Models
| Model | Idea |
| --- | --- |
| **Seasonal naive** | Same week last year. The baseline to beat. |
| **ETS (Holt-Winters)** | Exponential smoothing with damped additive trend and 52-week additive seasonality. |
| **Gradient boosting** | Linear trend + `HistGradientBoostingRegressor` on calendar features (week-of-year as sin/cos, Christmas flag). Trees can't extrapolate trend, hence the hybrid. |
| **Gradient boosting + weather** | As above, plus temperature, hot days and rain. |

> **Caveat:** the weather model is backtested with the *actual* weather of the forecast weeks. In production
> you'd use a weather forecast (good for about a week) or seasonal climatology, so treat its score as an
> upper bound on what weather can add."""),
    ("code", """predictions = run_backtest(data)
summary = summarise(predictions)
display(Markdown(to_markdown(summary)))"""),
    ("code", "forecast_chart(data, predictions)"),
    ("code", "error_chart(summary)"),
    ("md", "## 4. Error by fold\nIs the ranking consistent, or driven by one lucky window?"),
    ("code", """from forecasting.backtest import mape

by_fold = (
    predictions.groupby(["fold", "model"])
    .apply(lambda g: mape(g["actual"], g["forecast"]), include_groups=False)
    .unstack()
    .round(2)
)
by_fold"""),
    ("md", """## 5. Conclusions
- Read the table above: every model is compared on identical folds against the seasonal-naive baseline.
- Calendar structure (trend + seasonality + Christmas) is captured well by both ETS and boosting.
- Weather explains week-to-week swings that pure time-series models can't, so the weather model has the
  lowest error. In production its value depends on forecast-weather quality.

**Next steps:** prediction intervals (quantile loss or conformal), hierarchical forecasts by kiosk,
and training on weather *forecasts* instead of actuals."""),
]


def build(path: Path) -> None:
    notebook = nbf.v4.new_notebook()
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in CELLS]
    nbf.write(notebook, path)


if __name__ == "__main__":
    target = Path(__file__).with_name("sales_forecasting.ipynb")
    build(target)
    print(f"Wrote {target}")
