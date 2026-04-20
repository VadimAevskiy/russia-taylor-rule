"""Registry of the fifteen Taylor rule specifications.

Each specification maps onto an entry in Table 2.1 of Chapter 2 of the
thesis. The entries encode three pieces of information. First the list
of regressors on the right hand side. Second a flag that indicates
whether the specification contains a lag of the dependent variable.
Third the list of possible non linear transformations. The instruments
are common across specifications and are set in the configuration file.

Variable naming conventions
---------------------------
The regressor codes refer to the columns of the cleaned panel produced
by `taylor_rule_ru.data.transforms.build_clean_panel`.

- CPI_YOY              year over year inflation rate
- CPI_YOY_EXP_1M       one month ahead inflation expectations
- UNEMP_HP_GAP         unemployment gap from the HP filter
- UNEMP                unemployment rate in level (robustness appendix)
- REER_GAP             real effective exchange rate gap from the HP filter
- BRENT_GAP            oil price gap from the HP filter
- USDRUB_LOG           log of the nominal exchange rate
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Specification:
    """Static description of one Taylor rule specification."""

    model_id: int
    name: str
    regressors: List[str]
    has_smoothing: bool
    quadratic_terms: List[str] = field(default_factory=list)
    description: str = ""

    def full_regressor_list(self, interest_rate_code: str) -> List[str]:
        """Return the regressor list augmented with the constant and the lag."""
        base = ["const", *self.regressors]
        if self.has_smoothing:
            base.insert(1, f"{interest_rate_code}_LAG1")
        for q in self.quadratic_terms:
            base.append(f"{q}_SQ")
        return base


SPECIFICATIONS: dict[int, Specification] = {
    1: Specification(
        model_id=1,
        name="Model 1",
        regressors=["CPI_YOY", "UNEMP_HP_GAP"],
        has_smoothing=False,
        description="Current inflation and unemployment gap",
    ),
    2: Specification(
        model_id=2,
        name="Model 2",
        regressors=["CPI_YOY", "UNEMP_HP_GAP", "BRENT_GAP"],
        has_smoothing=False,
        description="Adds the oil price gap",
    ),
    3: Specification(
        model_id=3,
        name="Model 3",
        regressors=["CPI_YOY", "UNEMP_HP_GAP", "BRENT_GAP", "REER_GAP"],
        has_smoothing=False,
        description="Adds the real effective exchange rate gap",
    ),
    4: Specification(
        model_id=4,
        name="Model 4",
        regressors=["CPI_YOY", "UNEMP_HP_GAP"],
        has_smoothing=True,
        description="Smoothing plus current inflation",
    ),
    5: Specification(
        model_id=5,
        name="Model 5",
        regressors=["CPI_YOY", "UNEMP_HP_GAP", "REER_GAP"],
        has_smoothing=True,
        description="Smoothing plus real effective exchange rate",
    ),
    6: Specification(
        model_id=6,
        name="Model 6",
        regressors=["CPI_YOY", "UNEMP_HP_GAP", "REER_GAP", "BRENT_GAP"],
        has_smoothing=True,
        description="Smoothing plus both exchange rate and oil",
    ),
    7: Specification(
        model_id=7,
        name="Model 7",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP"],
        has_smoothing=False,
        description="Forward looking baseline",
    ),
    8: Specification(
        model_id=8,
        name="Model 8",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP", "BRENT_GAP"],
        has_smoothing=False,
        description="Forward looking with oil",
    ),
    9: Specification(
        model_id=9,
        name="Model 9",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP", "BRENT_GAP", "REER_GAP"],
        has_smoothing=False,
        description="Forward looking with oil and exchange rate",
    ),
    10: Specification(
        model_id=10,
        name="Model 10",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP"],
        has_smoothing=True,
        description="Forward looking with smoothing",
    ),
    11: Specification(
        model_id=11,
        name="Model 11",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP", "REER_GAP"],
        has_smoothing=True,
        description="Forward looking with smoothing and exchange rate",
    ),
    12: Specification(
        model_id=12,
        name="Model 12",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP", "REER_GAP", "BRENT_GAP"],
        has_smoothing=True,
        description="Best in sample specification of the thesis",
    ),
    13: Specification(
        model_id=13,
        name="Model 13",
        regressors=["CPI_YOY", "UNEMP_HP_GAP", "USDRUB_LOG"],
        has_smoothing=False,
        description="Current inflation with nominal exchange rate",
    ),
    14: Specification(
        model_id=14,
        name="Model 14",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP", "USDRUB_LOG"],
        has_smoothing=True,
        description="Forward looking with nominal exchange rate and smoothing",
    ),
    15: Specification(
        model_id=15,
        name="Model 15",
        regressors=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP", "REER_GAP", "BRENT_GAP"],
        has_smoothing=True,
        quadratic_terms=["CPI_YOY_EXP_1M", "UNEMP_HP_GAP"],
        description="Non linear specification with quadratic terms",
    ),
}


def get(model_id: int) -> Specification:
    """Return the specification with the given identifier."""
    if model_id not in SPECIFICATIONS:
        raise KeyError(f"Unknown model identifier {model_id}")
    return SPECIFICATIONS[model_id]


def all_models() -> List[int]:
    """Return the list of model identifiers in ascending order."""
    return sorted(SPECIFICATIONS.keys())
