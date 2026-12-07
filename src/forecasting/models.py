"""Forecasting models with one shared interface.

Every model is a function ``(train, future) -> np.ndarray`` where ``train`` is the
history (revenue plus weather columns) and ``future`` holds the rows to forecast:
its index and exogenous columns are known, its revenue is not used.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SEASON = 52
WEATHER_FEATURES = ["avg_max_temp_c", "hot_days", "rain_mm"]

Model = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def seasonal_naive(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Same week last year. The baseline every other model must beat."""
    horizon = len(future)
    if horizon > SEASON:
        raise ValueError("seasonal naive supports horizons up to one season")
    last_year = train["revenue"].iloc[-SEASON:].to_numpy()
    return last_year[:horizon]


def ets(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Holt-Winters exponential smoothing: damped additive trend, additive yearly seasonality."""
    model = ExponentialSmoothing(
        train["revenue"], trend="add", damped_trend=True, seasonal="add", seasonal_periods=SEASON
    ).fit(optimized=True)
    return model.forecast(len(future)).to_numpy()


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Features known in advance for any future week."""
    week = index.isocalendar().week.to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "week_sin": np.sin(2 * np.pi * week / 52.18),
            "week_cos": np.cos(2 * np.pi * week / 52.18),
            "christmas_week": (week >= 50).astype(int),
        },
        index=index,
    )


def _trend_plus_gbm(train: pd.DataFrame, future: pd.DataFrame, use_weather: bool) -> np.ndarray:
    """Linear trend for level and growth, gradient boosting for everything else.

    Tree models cannot extrapolate a trend, so the trend is removed first and the
    booster learns the residual from calendar (and optionally weather) features.
    """
    t_train = np.arange(len(train)).reshape(-1, 1)
    t_future = np.arange(len(train), len(train) + len(future)).reshape(-1, 1)
    trend = LinearRegression().fit(t_train, train["revenue"])
    residual = train["revenue"] - trend.predict(t_train)

    def features(frame: pd.DataFrame) -> pd.DataFrame:
        calendar = calendar_features(frame.index)
        return calendar.join(frame[WEATHER_FEATURES]) if use_weather else calendar

    booster = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3, random_state=0)
    booster.fit(features(train), residual)
    return trend.predict(t_future) + booster.predict(features(future))


def gbm_calendar(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Trend + gradient boosting on calendar features only."""
    return _trend_plus_gbm(train, future, use_weather=False)


def gbm_weather(train: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    """Trend + gradient boosting on calendar and weather features.

    Note: backtests use the actual weather of the forecast weeks. In production
    this would be a weather forecast (reliable for about a week) or climatology.
    """
    return _trend_plus_gbm(train, future, use_weather=True)


MODELS: dict[str, Model] = {
    "Seasonal naive": seasonal_naive,
    "ETS (Holt-Winters)": ets,
    "Gradient boosting": gbm_calendar,
    "Gradient boosting + weather": gbm_weather,
}
