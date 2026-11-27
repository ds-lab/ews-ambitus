from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal

from ews_eval.contract import OFFSET_COL
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.windowing import (
    EXPANDING_LABEL,
    EXPANDING_WINDOW,
    LATEST_MINUS_TRIAGE,
    ROLLING_AGGREGATIONS,
    VALUE_COL_FMT,
    _rolling_columns,
    _rolling_expr,
    parse_value_col,
    summarize_windows,
    time_offsets,
)

# a, b and c on an uneven clock: c has no row between 0 and 15
DF = pl.DataFrame({
    ID_COL: ["a", "a", "a", "b", "b", "b", "c", "c", "c"],
    CLOCK_COL: [datetime(2024, 1, 1, 0, m) for m in (0, 5, 10, 0, 15, 20, 0, 15, 20)],
    LABEL_COL: [0, 0, 0, 1, 1, 1, 0, 0, 0],
    "score": [1.0, None, 3.0, None, None, 3.0, 2.0, 1.0, 4.0],
})
SCORE_COLS = {"raw": "score"}


def test_runs_on_a_real_eval_config():
    cfg_path = Path(__file__).parents[2] / "configs/eval/mortality_48h_30min.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())["evaluation"]
    assert time_offsets(cfg)
    # the config asks for latest-triage, which subtracts the triage scores of the same rows;
    # any triage score serves this smoke test
    rows = summarize_windows(DF, SCORE_COLS, {**cfg, "aggregations": ["latest"]})
    triage_df = rows.select(
        ID_COL,
        OFFSET_COL,
        LABEL_COL,
        pl.lit(0.0).alias("score_raw_triage_none"),
    )
    assert summarize_windows(DF, SCORE_COLS, cfg, triage_df=triage_df).height > 0


def test_latest_is_the_most_recent_observed_score():
    # `latest` is the most recent observed score within the window, not the row at T.
    # (Every aggregate is read off the last row at or before T; real cohorts have a row in
    # every grid slot, this toy frame does not - c has none between 0 and 15.)
    last_cfg = {"aggregations": ["latest"], "rolling_window_size": ["none", "5m"],
                "time_offsets_range": {"start": 0, "end": 20, "step": 5}}
    got = summarize_windows(DF, SCORE_COLS, last_cfg)

    def at(pid, offset, col):
        return got.filter((pl.col(ID_COL) == pid) & (pl.col(OFFSET_COL) == offset))[col].item()

    assert at("a", 5, "score_raw_latest_none") == 1.0      # carried from T=0, row at 5 is null
    assert at("a", 5, "score_raw_latest_5m") is None       # 5 minutes old - outside (T-5, T]
    assert at("b", 10, "score_raw_latest_none") is None    # nothing observed yet
    assert at("c", 10, "score_raw_latest_none") == 2.0     # c's T=10 falls between rows 0 and 15
    assert at("b", 20, "score_raw_latest_5m") == 3.0

    # a 5m window drops a score once it is 5 minutes old
    gridded = pl.DataFrame({
        ID_COL: ["d"] * 3, CLOCK_COL: [datetime(2024, 1, 1, 0, m) for m in (0, 5, 10)],
        LABEL_COL: [1] * 3, "score": [2.0, None, None],
    })
    g = summarize_windows(gridded, SCORE_COLS, {**last_cfg, "time_offsets_range": {"start": 0, "end": 10, "step": 5}})
    assert g["score_raw_latest_5m"].to_list() == [2.0, None, None], g
    assert g["score_raw_latest_none"].to_list() == [2.0, 2.0, 2.0], g


# Every aggregation, against numpy over what the window sees. a's score on a 5-minute grid
# is 2, 4, -, 1, 9 - the 9 at T=20 is a spike any look-ahead would leak into T<20. b has
# no score until 10 and its mission ends there.
#
#   pid  T    expanding ("none")   "10m" = (T-10, T], ten minutes of slots
#   a    0    2                    2
#   a    5    2 4                  2 4
#   a    10   2 4                  4          2 is 10 min old; the null at 10 adds nothing
#   a    15   2 4 1                1          4 is 10 min old
#   a    20   2 4 1 9              1 9
#   b    0    -                    -          nothing observed: every aggregate null
#   b    5    -                    -
#   b    10   5                    5          no row at 15 or 20 - the mission is over
AGG_DF = pl.DataFrame({
    ID_COL: ["a"] * 5 + ["b"] * 3,
    CLOCK_COL: [datetime(2024, 1, 1, 0, m) for m in (0, 5, 10, 15, 20, 0, 5, 10)],
    LABEL_COL: [1] * 5 + [0] * 3,
    "score": [2.0, 4.0, None, 1.0, 9.0, None, None, 5.0],
})
SEES = {
    "none": {("a", 0): [2], ("a", 5): [2, 4], ("a", 10): [2, 4], ("a", 15): [2, 4, 1],
             ("a", 20): [2, 4, 1, 9], ("b", 0): [], ("b", 5): [], ("b", 10): [5]},
    "10m": {("a", 0): [2], ("a", 5): [2, 4], ("a", 10): [4], ("a", 15): [1],
            ("a", 20): [1, 9], ("b", 0): [], ("b", 5): [], ("b", 10): [5]},
}
# the most recent observed value, in time order - `latest` is not an order-free statistic
NUMPY = {
    "max": np.max, "min": np.min, "mean": np.mean, "median": np.median,
    "span": lambda v: np.max(v) - np.min(v),
    "std": lambda v: np.std(v, ddof=1) if len(v) > 1 else None,  # sample std; one value has none
    "latest": lambda v: v[-1],
    "meanmax": lambda v: (np.mean(v) + np.max(v)) / 2,
}
AGG_CFG = {"aggregations": [*NUMPY, "ewm"], "rolling_window_size": list(SEES),
           "time_offsets_range": {"start": 0, "end": 20, "step": 5}, "ewm_half_life": "5m"}


@pytest.fixture(scope="module")
def aggregated() -> dict:
    got = summarize_windows(AGG_DF, SCORE_COLS, AGG_CFG)
    return {(r[ID_COL], r[OFFSET_COL]): r for r in got.rows(named=True)}


def test_each_window_sees_only_its_past(aggregated):
    assert set(aggregated) == set(SEES["none"]), "b must have no row past the end of its mission"


@pytest.mark.parametrize("window", list(SEES))
@pytest.mark.parametrize("agg", list(NUMPY))
def test_aggregation_against_numpy(aggregated, agg, window):
    for key, seen in SEES[window].items():
        got = aggregated[key][f"score_raw_{agg}_{window}"]
        want = NUMPY[agg](np.array(seen, dtype=float)) if seen else None
        if want is None:
            assert got is None, f"{agg}/{window} at {key} saw {seen}, got {got}"
        else:
            assert got == pytest.approx(want, abs=1e-12), f"{agg}/{window} at {key} saw {seen}"


def test_ewm_by_hand(aggregated):
    # time-aware EWM with half-life 5m: alpha = 1 - 0.5 ** (dt / 5m), dt since the last
    # observed value. T=10 holds no score and carries 3 forward; at T=15 dt is 10 min.
    want = {0: 2.0, 5: 0.5 * 2 + 0.5 * 4, 10: 3.0, 15: 0.25 * 3 + 0.75 * 1, 20: 0.5 * 1.5 + 0.5 * 9}
    for t, value in want.items():
        assert aggregated[("a", t)]["score_raw_ewm_none"] == pytest.approx(value), t
        # the rolling window does not reach the EWM - its memory is the half-life alone, so
        # "ewm_10m" is the same column as "ewm_none" under another name
        assert aggregated[("a", t)]["score_raw_ewm_10m"] == pytest.approx(value), t


def test_meanmax_alone_matches_it_among_mean_and_max(aggregated):
    # mean and max are computed for meanmax but not handed out
    got = summarize_windows(AGG_DF, SCORE_COLS, {**AGG_CFG, "aggregations": ["meanmax"]})
    meanmax_cols = [f"score_raw_meanmax_{window}" for window in SEES]
    assert set(got.columns) == {ID_COL, OFFSET_COL, LABEL_COL, *meanmax_cols}
    for row in got.rows(named=True):
        for col in meanmax_cols:
            assert row[col] == aggregated[(row[ID_COL], row[OFFSET_COL])][col], col


@pytest.mark.parametrize("cfg, match", [
    ({"aggregations": ["mode"]}, "unknown"),
    ({"aggregations": ["slope"]}, "unknown"),
    ({"aggregations": []}, "must not be empty"),
    ({"aggregations": ["max"], "time_offsets_range": {"start": 0, "end": 20, "step": 0}}, "positive"),
    ({"aggregations": ["max"], "time_offsets_range": {"start": 20, "end": 0}}, "before start"),
    ({"aggregations": ["max"], "time_offsets_range": {"start": 0}}, "needs an `end`"),
])
def test_bad_config_is_refused(cfg, match):
    with pytest.raises(SystemExit, match=match):
        summarize_windows(AGG_DF, SCORE_COLS, {"time_offsets_range": {"start": 0, "end": 20, "step": 5}, **cfg})


def test_offsets_are_inclusive_and_relative_to_each_patient():
    assert time_offsets({"time_offsets_range": {"start": 0, "end": 20, "step": 5}}) == [0, 5, 10, 15, 20]
    # c starts an hour later than a: its T=0 is its own first row, not the cohort's
    late = AGG_DF.filter(pl.col(ID_COL) == "a").with_columns(
        pl.lit("c").alias(ID_COL), (pl.col(CLOCK_COL) + pl.duration(hours=1)).alias(CLOCK_COL))
    got = summarize_windows(pl.concat([AGG_DF, late]), SCORE_COLS, {**AGG_CFG, "aggregations": ["max"]})
    by_pid = {pid: g.drop(ID_COL) for (pid,), g in got.partition_by(ID_COL, as_dict=True).items()}
    assert by_pid["c"].equals(by_pid["a"])


@pytest.mark.parametrize("label, duration", [("15m", "15m"), (EXPANDING_LABEL, EXPANDING_WINDOW)])
def test_one_rolling_pass_matches_one_over_per_column(label, duration):
    # ids like p2 and p10, which the rolling context returns in another order than sorted;
    # 75% null scores, missions of uneven length and an uneven clock
    generator = np.random.default_rng(6)
    frames = []
    for patient in range(200):
        n_minutes = int(generator.integers(1, 60))
        minutes = np.sort(generator.choice(90, n_minutes, replace=False))
        scores = np.where(
            generator.random(n_minutes) < 0.75,
            np.nan,
            generator.integers(0, 15, n_minutes),
        )
        frames.append(
            pl.DataFrame(
                {
                    ID_COL: [f"p{patient}"] * n_minutes,
                    CLOCK_COL: [
                        datetime(2024, 1, 1) + timedelta(minutes=int(minute))
                        for minute in minutes
                    ],
                    "raw_score": scores,
                }
            )
        )
    rows = (
        pl.concat(frames)
        .with_columns(pl.col("raw_score").fill_nan(None))
        .with_columns(norm_score=pl.col("raw_score") / 20)
        .sort([ID_COL, CLOCK_COL])
    )
    score_cols = {"raw": "raw_score", "norm": "norm_score"}
    aggregations = [*ROLLING_AGGREGATIONS, "span", "meanmax"]

    got = _rolling_columns(rows, score_cols, label, duration, aggregations)
    want = rows.select(
        _rolling_expr(agg, col, duration, "60s")
        .over(ID_COL)
        .alias(VALUE_COL_FMT.format(kind=kind, agg=agg, size=label))
        for kind, col in score_cols.items()
        for agg in aggregations
    )
    # std sums in another order in the rolling context than in the single expression, so it
    # differs in the last bits (~1e-15); every other aggregation must match exactly
    std_columns = [column for column in want.columns if "_std_" in column]
    assert got.drop(std_columns).equals(want.drop(std_columns)), (got, want)
    assert_frame_equal(
        got.select(std_columns),
        want.select(std_columns),
        check_exact=False,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


# latest - triage on AGG_DF. The triage frame is written by hand, shaped as triage_windows
# returns it: one row per (patient, offset), the first-value score of the unmasked cohort.
#
#   pid  T    latest   triage   latest - triage
#   a    0    2        3        -1
#   a    5    4        3         1
#   a    10   4        3         1    the null at 10 adds nothing - latest is still the 4
#   a    15   1        5        -4    a vital first recorded at 15 raises the triage score
#   a    20   9        5         4
#   b    0    -        -         -    nothing observed: no latest, no triage
#   b    5    -        -         -
#   b    10   5        2         3
TRIAGE_DF = pl.DataFrame(
    {
        ID_COL: ["a"] * 5 + ["b"] * 3,
        OFFSET_COL: [0, 5, 10, 15, 20, 0, 5, 10],
        LABEL_COL: [1] * 5 + [0] * 3,
        "score_raw_triage_none": [3.0, 3.0, 3.0, 5.0, 5.0, None, None, 2.0],
    },
    schema_overrides={OFFSET_COL: pl.Int64},
)
CHANGE_CFG = {
    "aggregations": [LATEST_MINUS_TRIAGE],
    "rolling_window_size": ["none", "10m"],
    "time_offsets_range": {"start": 0, "end": 20, "step": 5},
}


def test_latest_minus_triage_subtracts_the_triage_score_at_the_same_offset():
    got = summarize_windows(AGG_DF, SCORE_COLS, CHANGE_CFG, triage_df=TRIAGE_DF)
    want = [-1.0, 1.0, 1.0, -4.0, 4.0, None, None, 3.0]
    # within 10 minutes every latest score above is still recent enough, so both windows agree
    assert got[f"score_raw_{LATEST_MINUS_TRIAGE}_none"].to_list() == want, got
    assert got[f"score_raw_{LATEST_MINUS_TRIAGE}_10m"].to_list() == want, got
    # `latest` is computed for the difference, but only reported when it is asked for
    assert got.columns == [
        ID_COL,
        OFFSET_COL,
        LABEL_COL,
        f"score_raw_{LATEST_MINUS_TRIAGE}_none",
        f"score_raw_{LATEST_MINUS_TRIAGE}_10m",
    ]
    # the name survives the round trip through parse_value_col: no underscore in it
    assert parse_value_col(f"score_raw_{LATEST_MINUS_TRIAGE}_10m") == {
        "score_kind": "raw",
        "aggregation": LATEST_MINUS_TRIAGE,
        "window": "10m",
    }


def test_latest_minus_triage_next_to_latest_leaves_latest_unchanged():
    both_cfg = {**CHANGE_CFG, "aggregations": ["latest", LATEST_MINUS_TRIAGE]}
    got = summarize_windows(AGG_DF, SCORE_COLS, both_cfg, triage_df=TRIAGE_DF)
    alone = summarize_windows(AGG_DF, SCORE_COLS, {**CHANGE_CFG, "aggregations": ["latest"]})
    for window in ("none", "10m"):
        latest_col = f"score_raw_latest_{window}"
        assert got[latest_col].equals(alone[latest_col]), window


def test_latest_minus_triage_needs_the_triage_scores():
    with pytest.raises(ValueError, match="triage"):
        summarize_windows(AGG_DF, SCORE_COLS, CHANGE_CFG)
    # a score kind the triage frame does not carry (triage scored without `normalize`)
    two_kinds = AGG_DF.with_columns((pl.col("score") / 20).alias("score_norm"))
    with pytest.raises(ValueError, match="score_norm_triage_none"):
        summarize_windows(
            two_kinds,
            {"raw": "score", "norm": "score_norm"},
            CHANGE_CFG,
            triage_df=TRIAGE_DF,
        )
