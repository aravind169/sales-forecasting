"""Weekly sales data: real Adelaide weather plus a seeded synthetic sales series.

Weather comes from the Open-Meteo historical weather API (https://open-meteo.com,
CC BY 4.0) for Adelaide, aggregated to weeks and committed as a snapshot.
Sales are synthetic: a fictional chain of Adelaide drinks kiosks whose weekly
revenue depends on trend, yearly seasonality, the Christmas peak, and how hot
the week actually was.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEATHER_CSV = PROJECT_ROOT / "data" / "reference" / "adelaide_weather_weekly.csv"
SALES_CSV = PROJECT_ROOT / "data" / "weekly_sales.csv"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
ADELAIDE = {"latitude": -34.93, "longitude": 138.60}
START, END = "2021-01-04", "2025-12-28"  # whole Monday-to-Sunday weeks
SEED = 7


def fetch_weather(start: str = START, end: str = END, timeout: int = 60) -> pd.DataFrame:
    """Daily max temperature and rainfall for Adelaide, aggregated to weeks starting Monday."""
    params = {
        **ADELAIDE,
        "start_date": start,
        "end_date": end,
        "daily": "temperature_2m_max,precipitation_sum",
        "timezone": "Australia/Adelaide",
    }
    response = requests.get(OPEN_METEO_URL, params=params, timeout=timeout)
    response.raise_for_status()
    daily = pd.DataFrame(response.json()["daily"]).rename(
        columns={"time": "date", "temperature_2m_max": "max_temp_c", "precipitation_sum": "rain_mm"}
    )
    daily["date"] = pd.to_datetime(daily["date"])
    weekly = (
        daily.set_index("date")
        .resample("W-MON", label="left", closed="left")
        .agg(avg_max_temp_c=("max_temp_c", "mean"), hot_days=("max_temp_c", lambda s: int((s >= 35).sum())),
             rain_mm=("rain_mm", "sum"))
        .round(2)
        .reset_index()
        .rename(columns={"date": "week_start"})
    )
    return weekly


def generate_sales(weather: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Synthetic weekly revenue driven by trend, season, Christmas and real temperature."""
    rng = np.random.default_rng(seed)
    weeks = pd.to_datetime(weather["week_start"])
    t = np.arange(len(weeks))
    week_of_year = weeks.dt.isocalendar().week.to_numpy(dtype=float)

    trend = 42_000 + 55 * t
    season = 3_500 * np.cos(2 * np.pi * (week_of_year - 2) / 52.18)  # peaks in the southern summer
    christmas = np.where(week_of_year >= 51, 9_000, 0) + np.where(week_of_year == 50, 4_000, 0)
    heat = 900 * (weather["avg_max_temp_c"].to_numpy() - 22) + 1_500 * weather["hot_days"].to_numpy()
    rain = -60 * weather["rain_mm"].to_numpy()
    noise = rng.normal(0, 1_400, len(weeks))

    revenue = np.maximum(trend + season + christmas + heat + rain + noise, 5_000).round(2)
    return pd.DataFrame({"week_start": weeks, "revenue": revenue}).merge(
        weather.assign(week_start=weeks), on="week_start"
    )


def load_sales(weather_csv: Path = WEATHER_CSV) -> pd.DataFrame:
    """Weekly sales with weather columns, indexed by week (frequency W-MON)."""
    weather = pd.read_csv(weather_csv, parse_dates=["week_start"])
    sales = generate_sales(weather).set_index("week_start")
    sales.index.freq = "W-MON"
    return sales


if __name__ == "__main__":
    WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)
    weekly_weather = fetch_weather()
    weekly_weather.to_csv(WEATHER_CSV, index=False)
    print(f"Saved {len(weekly_weather)} weeks of Adelaide weather to {WEATHER_CSV}")
