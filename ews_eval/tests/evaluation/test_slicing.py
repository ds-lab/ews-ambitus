from datetime import datetime, timedelta

import polars as pl
import pytest

from ews_eval.data.contract import AGE_COL, CLOCK_COL, ID_COL, LABEL_COL, SEX_COL
from ews_eval.evaluation.slicing import (
    NEVER,
    SEX_VAR,
    UNKNOWN,
    _band_names,
    build_slice_table,
    print_slice_summary,
    slice_settings,
    slice_summary,
    slice_vars_for,
)
from ews_eval.evaluation.windowing import summarize_windows


def test_slicing():
    OFFSET = 60
    start = datetime(2024, 1, 1)

    def trajectory(
        pid: str, minutes: int, hr_every: int | None, sbp_every: int | None
    ) -> list[dict]:
        """One patient on a 1-minute grid: hr every `hr_every`, sbp every `sbp_every` minutes."""
        return [
            {
                ID_COL: pid,
                CLOCK_COL: start + timedelta(minutes=m),
                "hr": 80.0 if hr_every and m % hr_every == 0 else None,
                "sbp": 120.0 if sbp_every and m % sbp_every == 0 else None,
            }
            for m in range(minutes)
        ]

    # A..D reach T=60 (61 slots in the window); E stops at 29 minutes and must not be
    # sliced at all. A is assessed every minute, completely; B every 5 minutes, hr only;
    # C every 10 minutes, completely; D never.
    cohort = pl.DataFrame(
        trajectory("A", 70, 1, 1) + trajectory("B", 70, 5, None)
        + trajectory("C", 90, 10, 10) + trajectory("D", 70, None, None)
        + trajectory("E", 30, 1, 1)
    )
    labels = pl.DataFrame({ID_COL: list("ABCDE"), LABEL_COL: [0, 1, 0, 1, 0]},
                          schema={ID_COL: pl.String, LABEL_COL: pl.Int8})
    covariates = pl.DataFrame({
        ID_COL: list("ABCDE"),
        AGE_COL: [25.0, 70.0, None, 85.0, 40.0],
        # a lowercase spelling, the source's own `U`, nothing recorded, then plain codes
        SEX_COL: ["f", "U", None, "M", "F"],
    })

    cfg = slice_settings({"slices": {}})
    table = build_slice_table(cohort, labels, covariates, cfg, {"CEWS": ["rr", "hr", "sbp", "o2sat"]})

    levels = {(r["slice_var"], r[ID_COL]): r["slice_level"] for r in table.iter_rows(named=True)}

    # the population is exactly who summarize_windows keeps at T
    aligned = cohort.join(labels, on=ID_COL).with_columns(pl.lit(1.0).alias("score"))
    windows = summarize_windows(
        aligned, {"raw": "score"},
        {"aggregations": ["max"], "time_offsets_range": {"start": OFFSET, "end": OFFSET}},
    )
    evaluated = set(windows[ID_COL].to_list())
    assert evaluated == {"A", "B", "C", "D"}, evaluated

    # every slice variable partitions that population: each patient exactly once
    for var, group in table.group_by("slice_var"):
        assert sorted(group[ID_COL].to_list()) == sorted(evaluated), (var, group)

    # hr: A misses nothing, B 48 of 61 slots, C 54 of 61, D everything
    assert levels[("missing:hr", "A")] == "low"
    assert levels[("missing:hr", "B")] == "mid"
    assert levels[("missing:hr", "C")] == "high"
    assert levels[("missing:hr", "D")] == NEVER
    # a vital's level spans the number of values in the window, not the share: B's 13 hr
    # values (one every 5 minutes over 61 slots)
    hr_mid = table.filter((pl.col("slice_var") == "missing:hr") & (pl.col("slice_level") == "mid"))
    assert hr_mid.select("slice_lo", "slice_hi").row(0) == (13.0, 13.0), hr_mid
    # sbp: B never has one either, so only A and C are binned
    assert levels[("missing:sbp", "A")] == "low"
    assert levels[("missing:sbp", "C")] == "high"
    assert levels[("missing:sbp", "B")] == NEVER
    # per occasion: A and C are complete, B always lacks sbp - C is the most rarely measured
    # patient but not the least complete one, which the per-vital shares cannot tell
    assert levels[("missing_per_occasion:CEWS", "A")] == "low"
    assert levels[("missing_per_occasion:CEWS", "C")] == "low"
    assert levels[("missing_per_occasion:CEWS", "B")] == "high"
    assert levels[("missing_per_occasion:CEWS", "D")] == NEVER
    # age: bands read clinically, and a missing age is its own level
    assert levels[("age", "A")] == "18-39" and levels[("age", "B")] == "65-79"
    assert levels[("age", "C")] == UNKNOWN and levels[("age", "D")] == "80+"
    # sex: f/F/M read as female/male, the source's own `U` keeps its spelling as its own
    # level, and a patient the source says nothing about is `unknown`
    assert levels[("sex", "A")] == "female" and levels[("sex", "D")] == "male"
    assert levels[("sex", "B")] == "U" and levels[("sex", "C")] == UNKNOWN
    # a category spans no numeric range, so it must leave both bounds null
    sex_rows = table.filter(pl.col("slice_var") == SEX_VAR)
    assert sex_rows["slice_lo"].null_count() == sex_rows.height
    assert sex_rows["slice_hi"].null_count() == sex_rows.height
    # female first, male second, the source's extras next, `unknown` last
    assert dict(zip(sex_rows["slice_level"], sex_rows["level_order"])) == {
        "female": 0, "male": 1, "U": 2, UNKNOWN: 3
    }, sex_rows
    # C's trajectory is the longest (89 min against 69), so it lands in the top bin
    assert levels[("trajectory_min", "C")] == "high"

    summary = slice_summary(table, labels, min_positives=1)
    print_slice_summary(summary)
    assert summary.filter(pl.col("slice_var") == "missing:sbp")["patients"].sum() == 4

    available = table["slice_var"].unique().to_list()
    assert slice_vars_for("CEWS", ["rr", "hr", "sbp", "o2sat"], available) == [
        "missing_per_occasion:CEWS",
        "missing:sbp",
        "missing:hr",
        "age",
        "sex",
        "trajectory_min",
    ]
    assert _band_names([18, 40, 65, 80]) == ["<18", "18-39", "40-64", "65-79", "80+"]

    # a sex-only config is a valid one: switching the other families off must not be read
    # as switching every family off
    only_sex = slice_settings(
        {"slices": {"missingness": None, "age_bands": None, "trajectory_length": None}}
    )
    assert only_sex["sex"] is True
    assert slice_settings({"slices": {"sex": None}})["sex"] is False

    for bad in ({"slices": {"mask_ids": ["full"]}}, {"slices": {"age_bands": [40, 18]}},
                {"slices": {"missingness": {"bins": 1}}}, {"slices": {"bogus": 1}}, {},
                {"slices": {"sex": "yes"}},
                {"slices": {"reference_levels": ["age"]}},
                {"slices": {"reference_levels": {"age": 65}}},
                {"slices": {"reference_levels": ["age"]}},
                {"slices": {"reference_levels": {"age": 65}}},
                {"slices": {"missingness": None, "age_bands": None, "sex": False,
                            "trajectory_length": None}}):
        with pytest.raises(SystemExit):
            slice_settings(bad)
    assert slice_settings({"slices": {}}, offset=30)["offset"] == 30
    assert slice_settings({"slices": {}})["reference_levels"] == {}
    configured = {"slices": {"reference_levels": {"age": "65-79"}}}
    assert slice_settings(configured)["reference_levels"] == {"age": "65-79"}
    assert slice_settings({"slices": {}})["reference_levels"] == {}
    assert slice_settings({"slices": {"reference_levels": {"age": "65-79"}}})["reference_levels"] == {
        "age": "65-79"
    }
