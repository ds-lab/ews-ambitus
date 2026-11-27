from datetime import datetime, timedelta

import polars as pl
import pytest

from ews_eval.data.contract import CLOCK_COL, ID_COL
from ews_eval.data.timeseries import shape_timeseries


def _ts(minute: int) -> datetime:
    return datetime(2024, 1, 1, 10, minute)


def test_outliers_go_per_reading_before_the_slot_mean():
    # x: HR 400 at 10:00 is an outlier, so the grid starts at the 10:02 reading; the 10:30
    # reading is nothing but an outlier, so it must neither extend the trajectory nor count
    # as a timepoint. y is clean.
    readings = pl.DataFrame({
        ID_COL: ["x"] * 4 + ["y"] * 3,
        CLOCK_COL: [_ts(0), datetime(2024, 1, 1, 10, 2), _ts(20), _ts(30), _ts(0), _ts(5), _ts(10)],
        "hr": [400.0, 100.0, 90.0, 999.0, 80.0, 80.0, 80.0],
    })
    limits = {"heart_rate": [15, 300]}
    shaped = shape_timeseries(readings, grid_interval_min=5, outlier_limits=limits)
    x = shaped.filter(pl.col(ID_COL) == "x")
    assert x.drop_nulls("hr")["hr"].to_list() == [100.0, 90.0], x
    # 10:20 is 18 minutes after 10:02 and lands in the slot ending 20 minutes after it
    assert x[CLOCK_COL].max() == _ts(22), "an outlier-only reading set the mission end"
    kept = shape_timeseries(readings, grid_interval_min=5, outlier_limits=limits, minimum_timepoints=3)
    assert set(kept[ID_COL]) == {"y"}, "x has two plausible readings - the outlier counted as a third"


def test_avpu_is_the_slots_earliest_reading_that_has_one():
    # z starts at 10:00; the slot (10:00, 10:05] gets, in file order and not time order,
    # a 10:01 row with HR only, a 10:03 row Voice and a 10:02 row Alert. The slot must be
    # Alert - not null, and not Voice.
    readings = pl.DataFrame({
        ID_COL: ["z"] * 4,
        CLOCK_COL: [datetime(2024, 1, 1, 10, m) for m in (0, 1, 3, 2)],
        "hr": [80.0, 90.0, None, None],
        "avpu": [None, None, "Voice", "Alert"],
    })
    slot = shape_timeseries(readings, grid_interval_min=5).filter(pl.col(CLOCK_COL) == _ts(5))
    assert slot["avpu"].to_list() == ["Alert"] and slot["hr"].to_list() == [90.0], slot



def test_slot_means_stay_unrounded():
    # Two readings in one slot: HR 90 and 93 average to 91.5, temp 38.0 and 38.13 to
    # 38.065. The grid keeps the means; earlywarn rounds them half-up to the ruleset's
    # precision when it scores (tests/scoring/test_ews.py), so there is one rounding rule.
    readings = pl.DataFrame({
        ID_COL: ["v"] * 3,
        CLOCK_COL: [datetime(2024, 1, 1, 10, minute) for minute in (0, 1, 2)],
        "hr": [80.0, 90.0, 93.0],
        "temp": [37.0, 38.0, 38.13],
    })
    shaped = shape_timeseries(readings, grid_interval_min=5)
    slot = shaped.filter(pl.col(CLOCK_COL) == _ts(5))
    assert slot["hr"].to_list() == [91.5], slot
    assert slot["temp"].to_list() == [pytest.approx(38.065)], slot


def test_rows_without_an_ews_vital_neither_start_nor_end_nor_count():
    # u: glucose alone at 10:00 and etCO2 alone at 10:20 - no ruleset scores either - and
    # HR at 10:05, 10:10 and 10:15. t0 is the first HR, the end the last one, and three
    # timepoints remain.
    readings = pl.DataFrame({
        ID_COL: ["u"] * 5,
        CLOCK_COL: [_ts(0), _ts(5), _ts(10), _ts(15), _ts(20)],
        "hr": [None, 80.0, 82.0, 84.0, None],
        "glucose": [100.0, None, None, None, None],
        "etco2": [None, None, None, None, 35.0],
    })
    shaped = shape_timeseries(readings, grid_interval_min=5)
    assert shaped[CLOCK_COL].to_list() == [_ts(5), _ts(10), _ts(15)], shaped
    kept = shape_timeseries(readings, grid_interval_min=5, minimum_timepoints=4)
    assert kept.height == 0, "the glucose and etCO2 rows counted as timepoints"

def test_slots_start_at_the_first_reading_and_end_at_their_clock():
    # 1-minute grid from w's first reading at 10:00:40: slot 10:00:40 is that reading alone,
    # slot 10:01:40 holds (10:00:40, 10:01:40] - the 10:01:10 and 10:01:40 readings - and
    # 10:03:30 goes to 10:03:40. No slot holds a reading from after its clock.
    at = lambda m, s: datetime(2024, 1, 1, 10, m, s)
    readings = pl.DataFrame({
        ID_COL: ["w"] * 4,
        CLOCK_COL: [at(0, 40), at(1, 10), at(1, 40), at(3, 30)],
        "hr": [60.0, 70.0, 90.0, 100.0],
    })
    shaped = shape_timeseries(readings, grid_interval_min=1)
    assert shaped[CLOCK_COL].to_list() == [at(0, 40), at(1, 40), at(2, 40), at(3, 40)]
    assert shaped["hr"].to_list() == [60.0, 80.0, None, 100.0]


# Patient bounds, measured on the grid - not on the raw readings (5-minute grid):
#
#   pid  readings at minute       slots with data   duration (slot to slot)
#   p1   0, 5, 10, 15, 20         5                 20
#   p2   0, 20                    2                 20   upsampled to 5 rows, still 2 timepoints
#   p3   0, 0, 0, 0, 0            1                 0    five readings at once, one slot
#   p4   3, 21                    2                 20   raw span 18 min, but slots 3 and 23
#   p5   0, 5, ..., 60            13                60
BOUNDS_READINGS = {
    "p1": [0, 5, 10, 15, 20],
    "p2": [0, 20],
    "p3": [0, 0, 0, 0, 0],
    "p4": [3, 21],
    "p5": list(range(0, 61, 5)),
}


@pytest.mark.parametrize("bounds, kept, why", [
    ({}, {"p1", "p2", "p3", "p4", "p5"}, "no bound, no filter"),
    ({"minimum_timepoints": 2}, {"p1", "p2", "p4", "p5"}, "p3's five readings share one timestamp"),
    ({"minimum_timepoints": 3}, {"p1", "p5"}, "the upsampled empty slots of p2 are not timepoints"),
    ({"minimum_duration_min": 20}, {"p1", "p2", "p4", "p5"}, "inclusive, and p4's 18 raw minutes span slots 3 to 23"),
    ({"minimum_duration_min": 21}, {"p5"}, "only p5 runs past 20"),
    ({"maximum_duration_min": 20}, {"p1", "p2", "p3", "p4"}, "inclusive upper bound"),
    ({"maximum_duration_min": 19}, {"p3"}, "a one-slot patient has duration 0"),
    ({"minimum_timepoints": 3, "maximum_duration_min": 20}, {"p1"}, "bounds combine with AND"),
])
def test_patient_bounds(bounds, kept, why):
    readings = pl.DataFrame({
        ID_COL: [pid for pid, minutes in BOUNDS_READINGS.items() for _ in minutes],
        CLOCK_COL: [_ts(0) + timedelta(minutes=m) for minutes in BOUNDS_READINGS.values() for m in minutes],
        "hr": 80.0,
    })
    shaped = shape_timeseries(readings, grid_interval_min=5, **bounds)
    assert set(shaped[ID_COL]) == kept, f"{why}: got {sorted(set(shaped[ID_COL]))}"
    # the bounds pick patients, they never cut a trajectory: a kept patient keeps every slot
    # from its first to its last reading, empty ones included
    lengths = dict(shaped.group_by(ID_COL).len().iter_rows())
    full = {"p1": 5, "p2": 5, "p3": 1, "p4": 5, "p5": 13}
    assert lengths == {pid: full[pid] for pid in kept}, lengths
