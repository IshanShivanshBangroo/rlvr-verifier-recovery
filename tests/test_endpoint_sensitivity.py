"""Hand-check statistical edge cases; fixtures are not model results."""
import importlib.util
from pathlib import Path

import pytest
from scipy.stats import beta


PATH = Path(__file__).resolve().parents[1] / "scripts/analyze_endpoint_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("endpoint_sensitivity", PATH)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_pairing_retains_direction_and_rejects_different_problems():
    counts = analysis.paired_counts(
        {"a": True, "b": True, "c": False, "d": False},
        {"a": True, "b": False, "c": True, "d": False})
    assert list(counts.values()) == [1, 1, 1, 1]
    with pytest.raises(ValueError, match="same nonempty"):
        analysis.paired_counts({"a": True}, {"b": True})


@pytest.mark.parametrize("b,c,p", [(0, 0, 1), (1, 3, 0.625), (2, 0, 0.5), (0, 1, 1)])
def test_exact_conditional_discordance_probabilities(b, c, p):
    assert analysis.exact_mcnemar(b, c) == p


def test_holm_keeps_original_order_and_is_monotonic_in_sorted_order():
    assert analysis.holm_adjust([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert analysis.holm_adjust([0.625, 0.5, 1, 1]) == [1, 1, 1, 1]


def test_zero_discordance_formula_matches_exact_beta_quantile_and_margin():
    assert analysis.zero_discordance_upper(32) == pytest.approx(beta.ppf(0.95, 1, 32))
    assert analysis.zero_discordance_upper(32) > 0.05
    assert analysis.zero_discordance_upper(58) > 0.05
    assert analysis.zero_discordance_upper(59) < 0.05
    with pytest.raises(ValueError):
        analysis.zero_discordance_upper(0)
