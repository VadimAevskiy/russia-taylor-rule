#!/usr/bin/env python
"""Script 01. Download every input series and build the processed panel.

Usage
-----
    python scripts/01_download_data.py

The script reads the default configuration and fetches every series
listed in the data registry. It writes the processed panel under
`data/processed/panel.parquet` and prints a short summary.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from taylor_rule_ru.config import load_config
from taylor_rule_ru.data.loader import build_panel, validate_panel
from taylor_rule_ru.data.transforms import build_clean_panel
from taylor_rule_ru.utils.logging import get_logger

logger = get_logger(__name__, log_file="results/logs/01_download.log")


def main() -> None:
    config = load_config()
    start = config.samples["full"].start
    end = config.samples["full"].end
    logger.info("Downloading data from %s to %s", start, end)
    panel = build_panel(start=start, end=end)
    cleaned = build_clean_panel(panel, hp_smoothing=config.hp_filter.smoothing_parameter)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet("data/processed/panel.parquet")
    logger.info("Wrote panel with shape %s to data/processed/panel.parquet", cleaned.shape)
    logger.info("Columns: %s", list(cleaned.columns))
    try:
        validate_panel(cleaned)
        logger.info("Panel passed validation. Ready for estimation.")
    except ValueError as exc:
        logger.error("Panel validation failed. %s", exc)
        raise


if __name__ == "__main__":
    main()
