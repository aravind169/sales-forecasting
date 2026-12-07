"""Rolling-origin backtesting and error metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecasting.models import MODELS, Model


def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean absolute percentage error, in percent."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.mean(np.abs((actual - forecast) / actual)) * 100)


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Root mean squared error, in the units of the series."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


@dataclass(frozen=True)
class Fold:
    """One backtest window: train on everything before ``test_start``, forecast ``horizon`` weeks."""

    number: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(index: pd.DatetimeIndex, n_folds: int = 6, horizon: int = 13) -> list[Fold]:
    """Expanding-window folds whose test windows tile the end of the series, oldest first."""
    if n_folds * horizon >= len(index):
        raise ValueError("not enough history for the requested folds")
    folds = []
    for number in range(n_folds):
        test_start_pos = len(index) - (n_folds - number) * horizon
        folds.append(
            Fold(
                number=number + 1,
                train_end=index[test_start_pos - 1],
                test_start=index[test_start_pos],
                test_end=index[test_start_pos + horizon - 1],
            )
        )
    return folds


def run_backtest(
    data: pd.DataFrame,
    models: dict[str, Model] = MODELS,
    n_folds: int = 6,
    horizon: int = 13,
) -> pd.DataFrame:
    """Forecast every fold with every model; one row per model, fold and week."""
    rows = []
    for fold in make_folds(data.index, n_folds, horizon):
        train = data.loc[: fold.train_end]
        test = data.loc[fold.test_start : fold.test_end]
        for name, model in models.items():
            forecast = model(train, test.drop(columns="revenue"))
            rows.append(
                pd.DataFrame(
                    {"model": name, "fold": fold.number, "week_start": test.index,
                     "actual": test["revenue"].to_numpy(), "forecast": forecast}
                )
            )
    return pd.concat(rows, ignore_index=True)


def summarise(predictions: pd.DataFrame, baseline: str = "Seasonal naive") -> pd.DataFrame:
    """MAPE and RMSE per model (averaged over folds), with improvement over the baseline."""
    per_fold = (
        predictions.groupby(["model", "fold"])
        .apply(lambda g: pd.Series({"mape": mape(g["actual"], g["forecast"]), "rmse": rmse(g["actual"], g["forecast"])}),
               include_groups=False)
        .reset_index()
    )
    summary = per_fold.groupby("model").agg(
        mape_pct=("mape", "mean"), mape_std=("mape", "std"), rmse=("rmse", "mean")
    )
    summary["rmse_vs_baseline_pct"] = (summary["rmse"] / summary.loc[baseline, "rmse"] - 1) * 100
    return summary.sort_values("rmse").round(2)
