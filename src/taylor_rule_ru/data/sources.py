"""Registry of public data sources.

Each logical series maps onto a list of FRED candidate tickers. The
loader tries each candidate in order and returns the first one that
responds. This makes the pipeline resilient to individual tickers that
OECD or BIS discontinue over time.

If every candidate fails the loader falls back on the CSV cache under
`data/raw/`. The repository ships with a bundled cache so the pipeline
works out of the box even without any network connection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class SourceSpec:
    """Description of one data series with a list of ticker candidates."""

    code: str
    candidates: tuple
    description: str

    @property
    def primary(self) -> str:
        """Return the first candidate ticker."""
        return self.candidates[0]


REGISTRY: dict[str, SourceSpec] = {
    "MOSPRIME_1M": SourceSpec(
        code="MOSPRIME_1M",
        candidates=("IR3TIB01RUM156N", "IRSTCI01RUM156N"),
        description="Russia short term interbank rate, OECD monthly, proxy for MOSPRIME",
    ),
    "FEDFUNDS": SourceSpec(
        code="FEDFUNDS",
        candidates=("FEDFUNDS",),
        description="Effective federal funds rate, monthly average",
    ),
    "EURIBOR_3M": SourceSpec(
        code="EURIBOR_3M",
        candidates=("IR3TIB01EZM156N", "IRSTCI01EZM156N"),
        description="Euro area three month interbank rate, OECD monthly",
    ),
    "CPI_LEVEL": SourceSpec(
        code="CPI_LEVEL",
        candidates=("RUSCPIALLMINMEI", "CPALCY01RUM661N"),
        description="Russia consumer price index level, OECD monthly",
    ),
    "UNEMP": SourceSpec(
        code="UNEMP",
        candidates=("LRHUTTTTRUM156S", "LRUNTTTTRUM156S", "LMUNRRTTRUM156S", "LRUN64TTRUM156S"),
        description="Russia unemployment rate, harmonised monthly",
    ),
    "REER": SourceSpec(
        code="REER",
        candidates=("RBRUBIS", "CCRETT01RUM661N"),
        description="Russia real effective exchange rate, BIS broad monthly",
    ),
    "USDRUB": SourceSpec(
        code="USDRUB",
        candidates=("EXRUUS", "CCUSMA02RUM618N"),
        description="US dollar to Russian ruble monthly",
    ),
    "BRENT": SourceSpec(
        code="BRENT",
        candidates=("MCOILBRENTEU",),
        description="Brent crude oil price, EIA via FRED monthly",
    ),
    "CPI_YOY_EXP_1M": SourceSpec(
        code="CPI_YOY_EXP_1M",
        candidates=(),  # synthesised from CPI_LEVEL in the transform layer
        description="Inflation expectations proxy built from forward realised inflation",
    ),
}


def all_codes() -> list[str]:
    """Return the list of series codes known to the registry."""
    return list(REGISTRY.keys())


# Columns that must be present in the cleaned panel for the estimation
# to run. If any of these is missing the pipeline raises a clean error
# before estimation instead of dying inside a joblib worker.
REQUIRED_COLUMNS: List[str] = [
    "MOSPRIME_1M",
    "CPI_YOY",
    "CPI_YOY_EXP_1M",
    "UNEMP_HP_GAP",
    "REER_GAP",
    "BRENT_GAP",
    "USDRUB_LOG",
]
