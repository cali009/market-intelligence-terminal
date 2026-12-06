"""
Contract tests for the Step 2 `trend_type` market taxonomy.

The taxonomy is a total, deterministic partition of
(price vs 200-day average) x (slope of the 200-day average) with one
validated depth overlay. These tests pin the decision table, its boundaries,
its precedence, and the label groups the engine keys risk decisions off.

They also pin the two things Step 2 deliberately removed, so that a future
change cannot quietly reintroduce a catch-all bucket or an unreachable
threshold:

  * "Volatile" (a catch-all that mixed two opposite structural states) and
    "Sideways" (an unvalidated "within 2% of the 50-day average" proximity
    rule) are not in the published vocabulary.
  * The overextension threshold is +10% of the 200-day average, not +15%.
    SPY and XIU never reached +15% above their 200-day average in the
    validation window, so a +15% rule could never fire at the deployment point.
"""

import pytest

from src.engine.trend_type import (
    TrendTypeClassifier,
    trend_type_classifier,
    OVEREXTENSION_DEPTH_PCT,
    TREND_TYPES,
    BULLISH_TREND_TYPES,
    NEUTRAL_TREND_TYPES,
    BEARISH_TREND_TYPES,
    NON_UPTREND_TREND_TYPES,
)


def classify(close, sma_200, slope):
    return trend_type_classifier.classify(close, sma_200, slope).trend_type


# --------------------------------------------------------------------------
# Decision table
# --------------------------------------------------------------------------

def test_above_and_rising_is_bull_below_the_overextension_threshold():
    assert classify(close=109.99, sma_200=100.0, slope=1.0) == "Bull"


def test_above_and_rising_beyond_the_threshold_is_overextended():
    assert classify(close=111.0, sma_200=100.0, slope=1.0) == "Overextended"


def test_overextension_threshold_is_plus_10_percent():
    """The threshold is +10% of the 200-day average.

    It is deliberately NOT +15%: SPY and XIU never traded 15% above their
    200-day average in the validation window (max depth 14.8% and 14.7%), so a
    +15% rule would have been a label that could never fire at the point where
    the platform actually classifies a market.
    """
    assert OVEREXTENSION_DEPTH_PCT == 10.0
    assert classify(close=109.99, sma_200=100.0, slope=1.0) == "Bull"
    assert classify(close=110.01, sma_200=100.0, slope=1.0) == "Overextended"


def test_depth_is_computed_with_the_same_arithmetic_as_the_validation_panel():
    """Depth = (close / SMA200 - 1) * 100, compared strictly.

    The comparison is made on the computed percentage (not on a price
    threshold) so that the engine reproduces the panel the taxonomy was
    validated on, bit for bit. At exactly +10% the percentage evaluates to
    10.000000000000009 in IEEE-754 arithmetic, which is above the threshold.
    """
    res = trend_type_classifier.classify(110.0, 100.0, 1.0)
    assert res.depth_pct == (110.0 / 100.0 - 1.0) * 100.0
    assert res.depth_pct > OVEREXTENSION_DEPTH_PCT
    assert res.trend_type == "Overextended"


def test_above_and_falling_is_fading():
    assert classify(close=105.0, sma_200=100.0, slope=-0.5) == "Fading"
    assert classify(close=120.0, sma_200=100.0, slope=-0.5) == "Fading"


def test_below_and_rising_is_pullback():
    assert classify(close=95.0, sma_200=100.0, slope=1.0) == "Pullback"
    assert classify(close=80.0, sma_200=100.0, slope=1.0) == "Pullback"


def test_below_and_falling_is_bear():
    assert classify(close=95.0, sma_200=100.0, slope=-0.5) == "Bear"
    assert classify(close=60.0, sma_200=100.0, slope=-0.5) == "Bear"


def test_price_exactly_on_the_200_day_average_is_not_above():
    """The rule is strictly `close > SMA200`; on the average counts as below."""
    assert classify(close=100.0, sma_200=100.0, slope=1.0) == "Pullback"
    assert classify(close=100.0, sma_200=100.0, slope=-0.5) == "Bear"


def test_zero_slope_is_not_rising():
    """A flat 200-day average is not a rising one, so `slope > 0` is the rule."""
    assert classify(close=105.0, sma_200=100.0, slope=0.0) == "Fading"
    assert classify(close=95.0, sma_200=100.0, slope=0.0) == "Bear"


def test_depth_overlay_only_applies_inside_the_above_and_rising_cell():
    """Depth must never override the structural quadrant.

    A deeply depressed price below a RISING 200-day average is still a
    Pullback, and a deeply depressed price below a FALLING one is still a
    Bear. There is no published 'Breakdown' state: it fired on 3 SPY sessions
    in a single episode and never on XIU, so it could not be validated at the
    deployment point.
    """
    assert classify(close=50.0, sma_200=100.0, slope=1.0) == "Pullback"
    assert classify(close=50.0, sma_200=100.0, slope=-0.5) == "Bear"
    assert classify(close=400.0, sma_200=100.0, slope=-0.5) == "Fading"


# --------------------------------------------------------------------------
# Totality, precedence and vocabulary
# --------------------------------------------------------------------------

def test_every_combination_maps_to_exactly_one_published_label():
    seen = set()
    for close in (50.0, 89.9, 90.0, 100.0, 100.1, 110.0, 110.1, 150.0):
        for slope in (-5.0, -0.01, 0.0, 0.01, 5.0):
            label = classify(close=close, sma_200=100.0, slope=slope)
            assert label in TREND_TYPES
            seen.add(label)
    assert seen == set(TREND_TYPES)


def test_retired_labels_are_gone():
    """'Volatile' and 'Sideways' were replaced by structural states."""
    for retired in ("Volatile", "Sideways"):
        assert retired not in TREND_TYPES
        for close in (50.0, 100.0, 150.0):
            for slope in (-1.0, 0.0, 1.0):
                assert classify(close=close, sma_200=100.0, slope=slope) != retired


def test_label_groups_partition_the_vocabulary():
    groups = set(BULLISH_TREND_TYPES) | set(NEUTRAL_TREND_TYPES) | set(BEARISH_TREND_TYPES)
    assert groups == set(TREND_TYPES)
    assert not (set(BULLISH_TREND_TYPES) & set(NEUTRAL_TREND_TYPES))
    assert not (set(BULLISH_TREND_TYPES) & set(BEARISH_TREND_TYPES))
    assert not (set(NEUTRAL_TREND_TYPES) & set(BEARISH_TREND_TYPES))


def test_label_groups_follow_the_measured_structure():
    """The engine's regime-fit mapping must follow the taxonomy, not a hunch.

    An intact uptrend (price above a RISING 200-day average) is the YES/BULLISH
    set. "Pullback" is the PARTIAL/NEUTRAL set: the long-term uptrend is still
    rising but the market has broken below the 200-day average. "Fading" and
    "Bear" are the NO/BEARISH set: the 200-day average is falling.
    """
    assert set(BULLISH_TREND_TYPES) == {"Bull", "Overextended"}
    assert set(NEUTRAL_TREND_TYPES) == {"Pullback"}
    assert set(BEARISH_TREND_TYPES) == {"Fading", "Bear"}


def test_non_uptrend_group_is_the_structural_successor_of_the_old_catch_all():
    """The old catch-all 'Volatile' bucket covered both mixed quadrants.

    The risk-off set (stop widening, invalidation sentinel) must therefore
    cover Fading and Pullback as well as Bear, or the platform would silently
    stop de-risking in half the states it used to.
    """
    assert set(NON_UPTREND_TREND_TYPES) == {"Fading", "Pullback", "Bear"}
    assert "Bull" not in NON_UPTREND_TREND_TYPES
    assert "Overextended" not in NON_UPTREND_TREND_TYPES


# --------------------------------------------------------------------------
# Inputs and provenance
# --------------------------------------------------------------------------

def test_missing_200_day_average_is_rejected_rather_than_guessed():
    for bad in (None, 0.0, -1.0):
        with pytest.raises(ValueError):
            trend_type_classifier.classify(100.0, bad, 1.0)


def test_missing_slope_is_treated_as_flat_not_rising():
    assert trend_type_classifier.classify(105.0, 100.0, None).trend_type == "Fading"
    assert trend_type_classifier.classify(95.0, 100.0, None).trend_type == "Bear"


def test_result_carries_the_measured_inputs_it_was_classified_from():
    res = trend_type_classifier.classify(112.0, 100.0, 3.0)
    assert res.trend_type == "Overextended"
    assert res.above_sma200 is True
    assert res.sma200_rising is True
    assert res.depth_pct == pytest.approx(12.0)
    assert "200-day average" in res.rationale
    assert "12.0%" in res.rationale


def test_rationale_is_generated_not_hardcoded():
    a = trend_type_classifier.classify(105.0, 100.0, -1.0).rationale
    b = trend_type_classifier.classify(125.0, 100.0, -1.0).rationale
    assert a != b
    assert "25.0%" in b
