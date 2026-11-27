from datetime import datetime

import polars as pl
import pytest

from ews_eval.data.contract import CLOCK_COL, EWS_VITAL_COLS, ID_COL
from ews_eval.scoring.ews import required_parameters, score_ews

RULESETS = ["NEWS", "MEWS", "CEWS", "qSOFA"]


def _minute(minute: int) -> datetime:
    return datetime(2024, 1, 1, 10, minute)


def test_ews_vitals_are_every_parameter_some_ruleset_scores():
    every_parameter = {param for ruleset in RULESETS for param in required_parameters(ruleset)}
    assert set(EWS_VITAL_COLS) == every_parameter


@pytest.mark.parametrize(
    "heart_rate, points",
    [
        (90.5, 1),  # half-up to 91, inside [91, 110]
        (90.4, 0),  # down to 90, inside [51, 90]
        (110.5, 2),  # half-up to 111, inside [111, 130]
    ],
)
def test_an_unrounded_slot_mean_scores_half_up(heart_rate, points):
    # shape_timeseries hands over slot means unrounded; earlywarn rounds them to the
    # ruleset's precision itself, so a mean between two closed ranges is not a missing value
    grid = pl.DataFrame(
        {
            ID_COL: ["a"],
            CLOCK_COL: [_minute(0)],
            "hr": [heart_rate],
        }
    )
    scored = score_ews(grid, "NEWS")
    assert scored["hr"].to_list() == [points], scored


# One patient on a 1-minute grid, NEWS with forward fill and assume-worst:
#
#   minute  measured            forward fill fills   scored?
#   0       glucose only        nothing to carry     no  - no NEWS vital seen yet
#   1       nothing             nothing to carry     no
#   2       hr 80               -                    yes - the first NEWS vital
#   3       nothing             hr 80                yes - imputation fills every minute on
#   4       rr 18               hr 80                yes
CROSSED_GRID = pl.DataFrame(
    {
        ID_COL: ["a"] * 5,
        CLOCK_COL: [_minute(minute) for minute in range(5)],
        "hr": [None, None, 80.0, None, None],
        "rr": [None, None, None, None, 18.0],
        "glucose": [100.0, None, None, None, None],
    }
)


def test_imputation_and_gap_strategy_leave_the_rows_before_the_first_vital_unscored():
    scored = score_ews(
        CROSSED_GRID,
        "NEWS",
        imputation_strategy="forward",
        gap_strategy="assume-worst",
    )
    is_scored = scored.select(
        pl.any_horizontal(pl.exclude(ID_COL, CLOCK_COL).is_not_null())
    ).to_series()
    assert is_scored.to_list() == [False, False, True, True, True], scored


def test_a_gap_strategy_alone_still_leaves_every_empty_row_unscored():
    scored = score_ews(CROSSED_GRID, "NEWS", gap_strategy="assume-worst")
    is_scored = scored.select(
        pl.any_horizontal(pl.exclude(ID_COL, CLOCK_COL).is_not_null())
    ).to_series()
    # without imputation minute 3 holds nothing measured and stays empty
    assert is_scored.to_list() == [False, False, True, False, True], scored
