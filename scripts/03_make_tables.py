#!/usr/bin/env python
"""Script 03. Write Tables 2.2 to 2.6.

Usage
-----
    python scripts/03_make_tables.py

The script reads the estimation pickle produced by Script 02 and writes
five CSV files under `results/tables/`.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from taylor_rule_ru.utils.logging import get_logger
from taylor_rule_ru.viz.tables import (
    write_breakpoint_table,
    write_estimate_table,
    write_j_difference_table,
)

logger = get_logger(__name__, log_file="results/logs/03_tables.log")

NESTED_PAIRS = [
    (1, 2, ["BRENT_GAP"]),
    (1, 3, ["BRENT_GAP", "REER_GAP"]),
    (4, 5, ["REER_GAP"]),
    (4, 6, ["BRENT_GAP", "REER_GAP"]),
    (8, 9, ["REER_GAP"]),
    (9, 10, []),
    (7, 11, ["REER_GAP"]),
    (11, 12, ["BRENT_GAP"]),
    (7, 12, ["BRENT_GAP", "REER_GAP"]),
]


def main() -> None:
    with open("results/estimates.pkl", "rb") as handle:
        results = pickle.load(handle)
    logger.info("Loaded %d estimation results", len(results))

    write_estimate_table(results, sample_name="full", file_suffix="2")
    write_estimate_table(results, sample_name="pre_it", file_suffix="3")
    write_estimate_table(results, sample_name="it", file_suffix="4")
    logger.info("Tables 2.2 to 2.4 written under results/tables/")

    write_j_difference_table(results, NESTED_PAIRS)
    logger.info("Table 2.5 written")

    # Table 2.6 requires the breakpoint date. The thesis uses 2014M10.
    # Rebuild before and after sub sample estimates.
    full_results = {m: results[(m, "full")] for m in set(k[0] for k in results) if (m, "full") in results}
    pre_results = {m: results[(m, "pre_it")] for m in set(k[0] for k in results) if (m, "pre_it") in results}
    post_results = {m: results[(m, "it")] for m in set(k[0] for k in results) if (m, "it") in results}
    write_breakpoint_table(full_results, pre_results, post_results)
    logger.info("Table 2.6 written")


if __name__ == "__main__":
    main()
