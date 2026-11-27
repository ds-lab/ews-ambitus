from datetime import datetime, timedelta

import polars as pl
import pytest

from ews_eval.data.contract import CLOCK_COL, ID_COL
from ews_eval.stage_a_compute import apply_full_filter

FEATURES = ["hr", "sbp"]

# The `full` mask keeps the complete cases, judged per measured row (5-minute slots):
#
#   pid  rows (hr, sbp, glucose)                         kept  why
#   A    (80,120,-) (82,118,-)                           yes   every row complete
#   B    (80,120,-) (82,  -,-)                           no    one row lost sbp
#   C    (80,120,-) (-,-,-) (-,-,95) (81,119,-)          yes   empty slot and glucose-only row feed no score
#   D    (-,-,-) (-,-,95)                                no    nothing complete - a patient needs one complete row
#   E    (-,120,-) (80,120,-)                            no    a row with sbp only is incomplete, hr does not come late
ROWS = {
    "A": [(80, 120, None), (82, 118, None)],
    "B": [(80, 120, None), (82, None, None)],
    "C": [(80, 120, None), (None, None, None), (None, None, 95), (81, 119, None)],
    "D": [(None, None, None), (None, None, 95)],
    "E": [(None, 120, None), (80, 120, None)],
}


def _cohort() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {ID_COL: pid, CLOCK_COL: datetime(2024, 1, 1) + timedelta(minutes=5 * i),
             "hr": hr, "sbp": sbp, "glucose": glucose}
            for pid, rows in ROWS.items()
            for i, (hr, sbp, glucose) in enumerate(rows)
        ],
        schema={ID_COL: pl.String, CLOCK_COL: pl.Datetime, "hr": pl.Float64,
                "sbp": pl.Float64, "glucose": pl.Float64},
    )


def test_full_filter_keeps_the_complete_cases():
    cohort = _cohort()
    full = apply_full_filter(cohort, FEATURES)
    assert set(full[ID_COL]) == {"A", "C"}, set(full[ID_COL])
    # a kept patient keeps its whole trajectory, empty slots included - the filter picks
    # patients, it does not drop rows
    assert full.equals(cohort.filter(pl.col(ID_COL).is_in(["A", "C"])))


def test_full_filter_judges_only_the_listed_features():
    # with hr alone, B's sbp gap no longer matters, and E's sbp-only row is a row without
    # a feature - ignored like an empty slot rather than counted as incomplete
    assert set(apply_full_filter(_cohort(), ["hr"])[ID_COL]) == {"A", "B", "C", "E"}


def test_full_filter_ignores_a_column_the_cohort_does_not_record():
    # a ruleset needs `temp` and the cohort has none: it is not judged, as in every other arm
    assert apply_full_filter(_cohort(), [*FEATURES, "temp"]).equals(
        apply_full_filter(_cohort(), FEATURES)
    )


def test_full_filter_with_only_unrecorded_columns_keeps_no_one():
    # the cohort records none of the required parameters: no patient can be complete
    assert apply_full_filter(_cohort(), ["temp", "avpu"]).height == 0


@pytest.mark.parametrize("features", [["hr"], FEATURES])
def test_full_filter_is_idempotent(features):
    once = apply_full_filter(_cohort(), features)
    assert apply_full_filter(once, features).equals(once)
