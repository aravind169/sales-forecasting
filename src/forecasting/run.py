"""Run the full backtest and write results and charts: ``python -m forecasting.run``."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from forecasting.backtest import run_backtest, summarise
from forecasting.data import PROJECT_ROOT, load_sales
from forecasting.plots import SURFACE, error_chart, forecast_chart, history_chart

IMAGES = PROJECT_ROOT / "images"
RESULTS = PROJECT_ROOT / "results"


def to_markdown(summary) -> str:
    lines = ["| Model | MAPE (%) | MAPE std | RMSE ($) | RMSE vs naive |", "| --- | --- | --- | --- | --- |"]
    for model, row in summary.iterrows():
        lines.append(
            f"| {model} | {row['mape_pct']:.2f} | {row['mape_std']:.2f} | {row['rmse']:,.0f} | "
            f"{row['rmse_vs_baseline_pct']:+.1f}% |"
        )
    return "\n".join(lines)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    IMAGES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    data = load_sales()
    predictions = run_backtest(data)
    summary = summarise(predictions)

    predictions.to_csv(RESULTS / "backtest_predictions.csv", index=False)
    summary.to_csv(RESULTS / "backtest_summary.csv")
    (RESULTS / "backtest_summary.md").write_text(to_markdown(summary) + "\n", encoding="utf-8")
    print(to_markdown(summary))

    save(history_chart(data), IMAGES / "history.png")
    save(forecast_chart(data, predictions), IMAGES / "backtest_forecasts.png")
    save(error_chart(summary), IMAGES / "backtest_errors.png")


if __name__ == "__main__":
    main()
