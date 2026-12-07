"""Tests for data, metrics, backtest design and models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting.backtest import make_folds, mape, rmse, run_backtest, summarise
from forecasting.data import load_sales
from forecasting.models import MODELS, seasonal_naive

HORIZON = 13


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return load_sales()


# Data ---------------------------------------------------------------------------


def test_sales_are_weekly_complete_and_reproducible(data: pd.DataFrame) -> None:
    assert len(data) == 260
    assert data.index.freqstr == "W-MON"
    assert not data.isna().any().any()
    pd.testing.assert_frame_equal(data, load_sales())  # seeded: identical on every run


def test_revenue_responds_to_real_temperature(data: pd.DataFrame) -> None:
    assert data["revenue"].corr(data["avg_max_temp_c"]) > 0.3


# Metrics ------------------------------------------------------------------------


def test_mape_and_rmse_on_known_values() -> None:
    actual, forecast = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert mape(actual, forecast) == pytest.approx(10.0)
    assert rmse(actual, forecast) == pytest.approx(np.sqrt((100 + 400) / 2))


# Backtest design ----------------------------------------------------------------


def test_folds_never_train_on_the_future_and_tile_the_end(data: pd.DataFrame) -> None:
    folds = make_folds(data.index, n_folds=6, horizon=HORIZON)
    assert len(folds) == 6
    for fold in folds:
        assert fold.train_end < fold.test_start
        assert len(data.loc[fold.test_start : fold.test_end]) == HORIZON
    for earlier, later in zip(folds, folds[1:]):
        assert later.test_start == earlier.test_end + pd.Timedelta(weeks=1)
    assert folds[-1].test_end == data.index[-1]


def test_too_many_folds_is_rejected(data: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        make_folds(data.index, n_folds=30, horizon=HORIZON)


def test_models_only_see_history_before_each_origin(data: pd.DataFrame) -> None:
    seen: list[tuple[pd.Timestamp, pd.Timestamp, bool]] = []

    def spy(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        seen.append((train.index.max(), future.index.min(), "revenue" in future.columns))
        return np.zeros(len(future))

    run_backtest(data, models={"spy": spy}, n_folds=3, horizon=HORIZON)
    assert all(train_end < future_start and not leaks for train_end, future_start, leaks in seen)


# Models -------------------------------------------------------------------------


def test_seasonal_naive_repeats_last_year(data: pd.DataFrame) -> None:
    train, future = data.iloc[:-HORIZON], data.iloc[-HORIZON:]
    expected = train["revenue"].iloc[-52 : -52 + HORIZON].to_numpy()
    np.testing.assert_array_equal(seasonal_naive(train, future), expected)
    with pytest.raises(ValueError):
        seasonal_naive(train, data.iloc[:60])


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_returns_a_finite_forecast_per_week(data: pd.DataFrame, name: str) -> None:
    train, future = data.iloc[:-HORIZON], data.iloc[-HORIZON:].drop(columns="revenue")
    forecast = MODELS[name](train, future)
    assert forecast.shape == (HORIZON,)
    assert np.isfinite(forecast).all()


def test_summary_ranks_models_against_the_baseline(data: pd.DataFrame) -> None:
    summary = summarise(run_backtest(data, n_folds=2, horizon=HORIZON))
    assert set(summary.index) == set(MODELS)
    assert summary.loc["Seasonal naive", "rmse_vs_baseline_pct"] == 0
    # Weather drives part of the synthetic series, so the weather model should beat the naive baseline.
    assert summary.loc["Gradient boosting + weather", "rmse"] < summary.loc["Seasonal naive", "rmse"]
