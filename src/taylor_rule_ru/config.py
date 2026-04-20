"""Configuration loading and validation.

This module reads YAML configuration files and returns validated objects.
Pydantic is used because it catches misconfigured files at load time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import yaml
from pydantic import BaseModel, Field


class SampleWindow(BaseModel):
    """Start and end date of a sample window in YYYY-MM format."""

    start: str
    end: str


class Variables(BaseModel):
    interest_rate: str
    inflation: str
    inflation_expectations: str
    unemployment_rate: str
    unemployment_gap: str
    real_effective_exchange_rate: str
    nominal_exchange_rate: str
    oil_price: str
    us_policy_rate: str
    euro_policy_rate: str


class HPFilter(BaseModel):
    smoothing_parameter: float


class GMMSettings(BaseModel):
    kernel: str = "bartlett"
    bandwidth: str = "newey_west_1994"
    max_lag_for_auto_bandwidth: int = 12
    number_of_stages: int = 2
    tolerance: float = 1.0e-8
    max_iterations: int = 500


class Instruments(BaseModel):
    series: List[str]
    lags: List[int]


class ForecastSettings(BaseModel):
    horizon_start: str
    horizon_end: str
    in_sample_end: str
    models: List[int]


class StructuralBreak(BaseModel):
    candidate_date: str


class Config(BaseModel):
    seed: int = 20210618
    samples: Dict[str, SampleWindow]
    variables: Variables
    hp_filter: HPFilter
    gmm: GMMSettings = Field(default_factory=GMMSettings)
    instruments: Instruments
    forecast: ForecastSettings
    structural_break: StructuralBreak


def load_config(path: Path | str | None = None) -> Config:
    """Load the default configuration file or a custom one.

    Parameters
    ----------
    path : path like, optional
        Location of the YAML configuration file. The default path resolves
        to the project config directory.

    Returns
    -------
    Config
        Validated configuration object.
    """
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Config.model_validate(raw)


def load_strategy_config(path: Path | str | None = None) -> dict:
    """Load the strategy configuration as a plain dictionary.

    The dictionary is returned as is because each strategy consumes a
    different schema.
    """
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "strategies.yaml"
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
