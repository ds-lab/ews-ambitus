from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ews_eval.contract import OFFSET_COL, score_col
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.triage import triage_windows
from ews_eval.evaluation.windowing import summarize_windows
from ews_eval.scoring.ews import score_ews


def test_triage():
    start = datetime(2024, 1, 1)

    def slot(pid: str, minute: int, label: int, **vitals) -> dict:
        return {ID_COL: pid, CLOCK_COL: start + timedelta(minutes=minute), LABEL_COL: label,
                **{v: vitals.get(v) for v in ("rr", "o2sat", "sbp", "hr", "temp", "avpu")}}

    # A: hr/rr/sbp/o2sat at 0, temp 39.5 first at 10 (then 37.0 at 15 - not the first value)
    # B: only hr until 5, mission over at 10
    cohort = pl.DataFrame([
        slot("A", 0, 1, rr=30.0, o2sat=90.0, sbp=85.0, hr=140.0),
        slot("A", 5, 1, hr=120.0),
        slot("A", 10, 1, temp=39.5),
        slot("A", 15, 1, temp=37.0, hr=60.0),
        slot("B", 0, 0, hr=80.0),
        slot("B", 5, 0, sbp=120.0),
        slot("B", 10, 0),
    ], schema_overrides={v: pl.Float64 for v in ("rr", "o2sat", "sbp", "hr", "temp")}
       | {"avpu": pl.String, LABEL_COL: pl.Int8})
    offsets = [0, 5, 10, 15]


    got = triage_windows(cohort, "NEWS", offsets, normalize=True)
    raw = {(r[ID_COL], r[OFFSET_COL]): r["score_raw_triage_none"] for r in got.rows(named=True)}

    # NEWS points: rr 30 -> 3, o2sat 90 -> 3, sbp 85 -> 3, hr 140 -> 3 = 12; temp 39.5 -> 2
    assert raw[("A", 0)] == 12.0 and raw[("A", 5)] == 12.0, raw   # hr stays 140, not 120
    assert raw[("A", 10)] == 14.0 and raw[("A", 15)] == 14.0, raw  # temp joins at 10, stays 39.5
    # B: hr 80 -> 0 at T=0; sbp 120 -> 0 at 5; no row at 15 - the mission ended at 10
    assert raw[("B", 0)] == 0.0 and ("B", 15) not in raw, raw
    assert "score_norm_triage_none" in got.columns

    # the triage set is the earliest value by clock, not by row position
    shuffled = triage_windows(cohort.sample(fraction=1.0, shuffle=True, seed=1), "NEWS", offsets,
                              normalize=True)
    assert shuffled.equals(got), (shuffled, got)

    # the rows are exactly the ones summarize_windows produces for the same trajectories
    probe = cohort.select(ID_COL, CLOCK_COL, LABEL_COL, pl.lit(1.0).alias("s"))
    windows = summarize_windows(probe, {"raw": "s"}, {
        "aggregations": ["latest"], "rolling_window_size": ["none"],
        "time_offsets_range": {"start": 0, "end": 15, "step": 5},
    })
    assert got.select(ID_COL, OFFSET_COL).equals(windows.select(ID_COL, OFFSET_COL)), (got, windows)

    # a gap strategy scores the vitals not recorded by T: at T=0 A has no temp yet, which
    # assume-worst charges the maximum (3), while B with no vital at all stays unscored
    worst = triage_windows(cohort, "NEWS", offsets, gap_strategy="assume-worst")
    w = {(r[ID_COL], r[OFFSET_COL]): r["score_raw_triage_none"] for r in worst.rows(named=True)}
    assert w[("A", 0)] > raw[("A", 0)], (w, raw)
    assert worst.select(ID_COL, OFFSET_COL).equals(got.select(ID_COL, OFFSET_COL))


NUMERIC_VITALS = {
    "rr": [8.0, 14.0, 22.0, 30.0],
    "o2sat": [90.0, 95.0, 99.0],
    "sbp": [85.0, 120.0, 230.0],
    "hr": [45.0, 80.0, 120.0, 140.0],
    "temp": [35.0, 37.0, 39.5],
}


@pytest.fixture(scope="module")
def random_cohort() -> pl.DataFrame:
    # few distinct values per vital, so many (patient, offset) rows share a set of first values
    generator = np.random.default_rng(4)
    start = datetime(2024, 1, 1)
    frames = []
    for patient in range(200):
        n_minutes = int(generator.integers(1, 40))
        recorded = generator.random((n_minutes, len(NUMERIC_VITALS) + 1)) < 0.15
        frames.append(
            pl.DataFrame(
                {
                    ID_COL: [f"p{patient}"] * n_minutes,
                    CLOCK_COL: [start + timedelta(minutes=minute) for minute in range(n_minutes)],
                    LABEL_COL: [patient % 3 == 0] * n_minutes,
                    **{
                        vital: np.where(
                            recorded[:, column],
                            generator.choice(values, n_minutes),
                            np.nan,
                        )
                        for column, (vital, values) in enumerate(NUMERIC_VITALS.items())
                    },
                    "avpu": [
                        str(level) if is_recorded else None
                        for level, is_recorded in zip(
                            generator.choice(["alert", "voice"], n_minutes),
                            recorded[:, -1],
                        )
                    ],
                },
                schema_overrides={"avpu": pl.String},
            )
        )
    return pl.concat(frames).with_columns(
        pl.col(list(NUMERIC_VITALS)).fill_nan(None),
        pl.col(LABEL_COL).cast(pl.Int8),
    )


def _triage_row_by_row(
    cohort: pl.DataFrame,
    offsets: list[int],
    gap_strategy: str | None,
) -> pl.DataFrame:
    """The triage scored the slow way: every (patient, offset) as a row of its own."""
    vitals = [*NUMERIC_VITALS, "avpu"]
    first_values = (
        cohort.with_columns(
            pl.col(CLOCK_COL).min().over(ID_COL).alias("t0"),
            pl.col(CLOCK_COL).max().over(ID_COL).alias("t_end"),
        )
        .join(pl.DataFrame({OFFSET_COL: offsets}, schema={OFFSET_COL: pl.Int64}), how="cross")
        .with_columns((pl.col("t0") + pl.duration(minutes=pl.col(OFFSET_COL))).alias("target"))
        # no row once the mission is over; only what was recorded by T
        .filter(pl.col("target") <= pl.col("t_end"), pl.col(CLOCK_COL) <= pl.col("target"))
        .group_by(ID_COL, OFFSET_COL)
        .agg(
            pl.col("target").first(),
            pl.col(LABEL_COL).first(),
            *[pl.col(vital).sort_by(CLOCK_COL).drop_nulls().first() for vital in vitals],
        )
    )
    scored = score_ews(
        first_values.select(pl.col(ID_COL), pl.col("target").alias(CLOCK_COL), *vitals),
        "NEWS",
        gap_strategy=gap_strategy,
        normalize=True,
    )
    return (
        first_values.join(
            scored.select(
                ID_COL,
                pl.col(CLOCK_COL).alias("target"),
                pl.col(score_col("NEWS")).alias("score_raw_triage_none"),
                pl.col(score_col("NEWS", normalized=True)).alias("score_norm_triage_none"),
            ),
            on=[ID_COL, "target"],
            how="left",
        )
        .select(ID_COL, OFFSET_COL, LABEL_COL, "score_raw_triage_none", "score_norm_triage_none")
        .sort([ID_COL, OFFSET_COL])
    )


@pytest.mark.parametrize(
    "gap_strategy",
    [None, "assume-normal", "assume-worst", "assume-row-worst"],
)
def test_scoring_each_distinct_set_once_matches_scoring_every_row(random_cohort, gap_strategy):
    offsets = [0, 5, 10, 20, 30]
    got = triage_windows(random_cohort, "NEWS", offsets, normalize=True, gap_strategy=gap_strategy)
    want = _triage_row_by_row(random_cohort, offsets, gap_strategy)
    assert got.equals(want), (got, want)
    # rows without a single vital by T stay unscored under every gap strategy - the cohort
    # must have some, or the rule in score_ews would go untested
    assert want["score_raw_triage_none"].null_count() > 0
