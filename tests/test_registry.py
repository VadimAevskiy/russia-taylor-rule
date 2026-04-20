"""Tests for the Taylor rule specification registry."""
from __future__ import annotations

from taylor_rule_ru.models.registry import SPECIFICATIONS, all_models, get


def test_fifteen_specifications_registered():
    assert set(all_models()) == set(range(1, 16))


def test_smoothing_flag_matches_thesis():
    # Models 4, 5, 6, 10, 11, 12, 14 and 15 contain the smoothing term.
    smoothing_models = {4, 5, 6, 10, 11, 12, 14, 15}
    for model_id in all_models():
        expected = model_id in smoothing_models
        assert SPECIFICATIONS[model_id].has_smoothing is expected


def test_quadratic_terms_exist_only_in_model_fifteen():
    for model_id in all_models():
        spec = SPECIFICATIONS[model_id]
        if model_id == 15:
            assert len(spec.quadratic_terms) == 2
        else:
            assert spec.quadratic_terms == []


def test_full_regressor_list_contains_const():
    spec = get(12)
    names = spec.full_regressor_list("MOSPRIME_1M")
    assert "const" in names
    assert "MOSPRIME_1M_LAG1" in names
