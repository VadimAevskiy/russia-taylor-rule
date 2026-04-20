#!/usr/bin/env python
"""Script 02. Estimate the fifteen specifications across the three samples.

Usage
-----
    python scripts/02_estimate_all.py

The script loads the processed panel, runs the parallel estimator, and
serialises the results to a pickle under `results/estimates.pkl`. The
pickle is used by subsequent scripts.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from taylor_rule_ru.config import load_config
from taylor_rule_ru.data.loader import validate_panel
from taylor_rule_ru.models.estimate import estimate_all
from taylor_rule_ru.utils.logging import get_logger

logger = get_logger(__name__, log_file="results/logs/02_estimate.log")


def main() -> None:
    config = load_config()
    panel = pd.read_parquet("data/processed/panel.parquet")
    logger.info("Loaded panel with shape %s", panel.shape)
    validate_panel(panel)
    results = estimate_all(panel, config)
    logger.info("Estimated %d combinations", len(results))
    Path("results").mkdir(parents=True, exist_ok=True)
    with open("results/estimates.pkl", "wb") as handle:
        pickle.dump(results, handle)
    logger.info("Wrote results to results/estimates.pkl")


if __name__ == "__main__":
    main()
