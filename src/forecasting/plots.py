"""Charts for the README and notebook."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
ACTUAL = "#0b0b0b"
# Fixed categorical order (one colour per model, never re-assigned by rank).
MODEL_COLOURS = {
    "Seasonal naive": "#b9b8b2",
    "ETS (Holt-Winters)": "#2a78d6",
    "Gradient boosting": "#eb6834",
    "Gradient boosting + weather": "#1baf7a",
}


def _style(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, color=TEXT_PRIMARY, pad=24, fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_SECONDARY)


def history_chart(data: pd.DataFrame) -> plt.Figure:
    """Weekly revenue alongside the real Adelaide temperature that drives part of it."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.6), dpi=150, sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    top.plot(data.index, data["revenue"] / 1000, color="#2a78d6", linewidth=1.6)
    top.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}k")
    _style(top, "Weekly revenue and Adelaide temperature",
           "Synthetic kiosk revenue (top) driven partly by real weekly average max temperature (bottom, Open-Meteo)")
    bottom.plot(data.index, data["avg_max_temp_c"], color="#eb6834", linewidth=1.2)
    bottom.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}°C")
    for ax in (top, bottom):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def forecast_chart(data: pd.DataFrame, predictions: pd.DataFrame, history_weeks: int = 52) -> plt.Figure:
    """Actuals vs every model's forecast across all backtest windows."""
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    start = predictions["week_start"].min()
    context = data.loc[start - pd.Timedelta(weeks=history_weeks):]
    ax.plot(context.index, context["revenue"] / 1000, color=ACTUAL, linewidth=1.6, label="Actual")
    for name, colour in MODEL_COLOURS.items():
        rows = predictions[predictions["model"] == name]
        for _, fold in rows.groupby("fold"):
            ax.plot(fold["week_start"], fold["forecast"] / 1000, color=colour, linewidth=1.4)
        ax.plot([], [], color=colour, linewidth=2, label=name)
    for fold_start in predictions.groupby("fold")["week_start"].min():
        ax.axvline(fold_start, color=GRID, linewidth=1, zorder=0)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}k")
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08),
              labelcolor=TEXT_SECONDARY)
    _style(ax, "Backtest: 13-week forecasts from six rolling origins",
           "Each vertical line is a forecast origin; models are refit on all data before it")
    fig.tight_layout()
    return fig


def error_chart(summary: pd.DataFrame) -> plt.Figure:
    """Mean backtest MAPE by model, best at the top."""
    data = summary.sort_values("mape_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    colours = [MODEL_COLOURS[m] for m in data.index]
    ax.barh(data.index, data["mape_pct"], height=0.55, color=colours,
            xerr=data["mape_std"], error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3})
    for y, (mape_value, rmse_value) in enumerate(zip(data["mape_pct"], data["rmse"])):
        ax.text(data["mape_pct"].max() * 1.35, y, f"MAPE {mape_value:.1f}%   RMSE ${rmse_value:,.0f}",
                va="center", fontsize=9, color=TEXT_PRIMARY)
    ax.set_xlim(0, data["mape_pct"].max() * 1.9)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax, "Backtest error by model (lower is better)",
           "Mean MAPE across six 13-week folds; whiskers show ±1 standard deviation across folds")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
