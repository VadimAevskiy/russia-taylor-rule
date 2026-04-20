"""Data loader.

The loader is organised around three ideas.

1. For every logical series the registry holds a list of candidate FRED
   tickers. The fetcher tries each one in order. The first one that
   returns a non empty series wins. This makes the pipeline resilient
   to individual tickers that OECD or BIS may discontinue.

2. If every candidate fails the loader falls back on a CSV cache under
   `data/raw/`. The repository ships with a bundled cache so the
   pipeline runs end to end without any network connection on a first
   install.

3. The loader validates the cleaned panel before handing it to the
   estimation layer. When a column that the fifteen specifications
   depend on is absent the loader raises a clear actionable error.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from ..utils.logging import get_logger
from .sources import REGISTRY, REQUIRED_COLUMNS, SourceSpec

logger = get_logger(__name__)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

_FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={ticker}"
_HEADERS = {"User-Agent": "taylor-rule-ru/0.1"}


def _ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(code: str) -> Path:
    return RAW_DIR / f"{code}.csv"


def _load_cache(code: str) -> Optional[pd.Series]:
    path = _cache_path(code)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    except (ValueError, KeyError) as exc:
        logger.warning("Cache file %s is malformed. %s", path, exc)
        return None
    if "value" not in df.columns:
        return None
    series = pd.to_numeric(df["value"], errors="coerce").dropna()
    if series.empty:
        return None
    return series.astype(float).rename(code)


def _save_cache(series: pd.Series, code: str) -> None:
    path = _cache_path(code)
    df = series.rename("value").to_frame()
    df.index.name = "date"
    df.to_csv(path)


def _fetch_fred_ticker(ticker: str) -> Optional[pd.Series]:
    """Fetch one FRED ticker and return a monthly series or None on failure."""
    url = _FRED_URL.format(ticker=ticker)
    try:
        response = requests.get(url, timeout=30, headers=_HEADERS)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.debug("FRED ticker %s not reachable. %s", ticker, exc)
        return None
    try:
        df = pd.read_csv(io.StringIO(response.text))
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("FRED ticker %s returned non CSV payload. %s", ticker, exc)
        return None
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = "observation_date" if "observation_date" in df.columns else "date"
    if date_col not in df.columns:
        return None
    df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    value_cols = [c for c in df.columns if c not in ("date", "observation_date")]
    if not value_cols:
        return None
    value_col = value_cols[0]
    df["value"] = pd.to_numeric(
        df[value_col].astype(str).str.strip().replace(".", None), errors="coerce"
    )
    series = (
        df.dropna(subset=["date", "value"])
        .set_index("date")["value"]
        .sort_index()
        .resample("ME")
        .last()
    )
    if series.dropna().empty:
        return None
    return series


def fetch_series(code: str, use_cache: bool = True) -> pd.Series:
    """Return a monthly series for the given code.

    The function tries each candidate ticker in order. If every candidate
    fails the cached CSV under `data/raw/<code>.csv` is used. If the
    cache is also absent the function returns an empty series so the
    caller can skip the code gracefully.
    """
    _ensure_dirs()
    spec = REGISTRY[code]

    if not spec.candidates:
        # Purely synthetic series, handled by the transform layer.
        cached = _load_cache(code)
        return cached if cached is not None else pd.Series(dtype=float, name=code)

    skip_fetch = os.environ.get("TAYLOR_RU_SKIP_FETCH") == "1"

    if use_cache and skip_fetch:
        cached = _load_cache(code)
        if cached is not None:
            return cached

    for ticker in spec.candidates:
        series = _fetch_fred_ticker(ticker)
        if series is None or series.dropna().empty:
            continue
        series = series.rename(code)
        try:
            _save_cache(series, code)
        except OSError as exc:  # pragma: no cover - cache failures are non fatal
            logger.debug("Could not write cache for %s. %s", code, exc)
        logger.info("Fetched %s from FRED ticker %s", code, ticker)
        return series

    cached = _load_cache(code)
    if cached is not None:
        logger.warning("All live tickers failed for %s. Using bundled cache.", code)
        return cached

    logger.warning(
        "Series %s has no reachable ticker and no cached file. Place a CSV under "
        "data/raw/%s.csv with columns date, value, or rerun with network access.",
        code,
        code,
    )
    return pd.Series(dtype=float, name=code)


def build_panel(
    codes: Optional[list[str]] = None,
    start: str = "2007-01",
    end: str = "2018-12",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return a monthly panel with every series aligned on month end."""
    if codes is None:
        codes = list(REGISTRY.keys())
    frames = []
    for code in codes:
        series = fetch_series(code, use_cache=use_cache)
        if series is None or series.dropna().empty:
            logger.info("Series %s is empty at fetch time", code)
            continue
        frames.append(series)
    if not frames:
        raise RuntimeError(
            "No series could be fetched or loaded from cache. "
            "Check your network connection or populate data/raw/ with CSV files."
        )
    panel = pd.concat(frames, axis=1).sort_index()
    panel = panel.loc[start:end]
    return panel


def validate_panel(panel: pd.DataFrame) -> None:
    """Raise a clear error if required columns are missing from the panel.

    The required columns are listed in `sources.REQUIRED_COLUMNS`. They
    are the columns that every Taylor rule specification depends on.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in panel.columns]
    if missing:
        raise ValueError(
            "The processed panel is missing the following required columns: "
            f"{missing}. This is usually because one or more raw series could "
            "not be downloaded. Check data/raw/ for cached CSV files or run "
            "scripts/01_download_data.py with network access."
        )
    # Also require at least twenty four months of complete observations.
    complete = panel.dropna(subset=REQUIRED_COLUMNS)
    if len(complete) < 24:
        raise ValueError(
            f"The processed panel has only {len(complete)} months with every "
            "required column. At least twenty four months are needed for the "
            "estimation. Check data/raw/ and rerun the download step."
        )
