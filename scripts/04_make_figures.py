#!/usr/bin/env python
"""Script 04. Produce Figures 2.1, 2.2 and 2.3.

Usage
-----
    python scripts/04_make_figures.py
"""
from __future__ import annotations

import pandas as pd

from taylor_rule_ru.config import load_config
from taylor_rule_ru.econometrics.forecasts import rolling_forecast
from taylor_rule_ru.utils.logging import get_logger
from taylor_rule_ru.viz.figures import figure_2_1_inflation, figure_2_2_rates, figure_2_3_forecast

logger = get_logger(__name__, log_file="results/logs/04_figures.log")


def main() -> None:
    config = load_config()
    panel = pd.read_parquet("data/processed/panel.parquet")

    p1 = figure_2_1_inflation(panel, target=4.0, start="2015-01")
    logger.info("Wrote %s", p1)

    p2 = figure_2_2_rates(panel, start="2007-01")
    logger.info("Wrote %s", p2)

    forecasts = {}
    for model_id in config.forecast.models:
        res = rolling_forecast(
            panel,
            model_id,
            config,
            config.forecast.in_sample_end,
            config.forecast.horizon_end,
        )
        forecasts[model_id] = res.predictions
        logger.info("Forecast Model %d RMSE %.3f", model_id, res.rmse)

    interest_rate_code = config.variables.interest_rate
    p3 = figure_2_3_forecast(panel[interest_rate_code], forecasts, start="2013-01")
    logger.info("Wrote %s", p3)


if __name__ == "__main__":
    main()
