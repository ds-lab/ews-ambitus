from datetime import datetime, timedelta

import polars as pl

from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.completeness import (
    ALL_GROUP,
    FOLLOW_COL,
    GROUP_COL,
    completion_curves,
    completion_summary,
    completion_times,
    ews_parameters,
    run_completeness,
    to_long,
)


def test_completeness(tmp_path):
    start = datetime(2024, 1, 1)

    def rows(pid: str, label: int, values: dict[str, dict[int, float]], minutes: int) -> list[dict]:
        """A patient on a 5-minute grid: `values[vital][minute]` where measured, null elsewhere."""
        return [
            {ID_COL: pid, CLOCK_COL: start + timedelta(minutes=m), LABEL_COL: label,
             **{v: at.get(m) for v, at in values.items()}}
            for m in range(0, minutes + 1, 5)
        ]

    # A: hr at 0, sbp at 10 -> complete at 10, and fresh(15) at 10 too
    # B: hr at 0, sbp at 20 -> cumulative at 20, but hr is 20 min old then; hr again at 25
    #    makes it fresh at 25
    # C: hr only, ends at 30 -> censored, never complete
    # D: both at 0 -> complete at 0
    cohort = pl.DataFrame(
        rows("A", 1, {"hr": {0: 80.0}, "sbp": {10: 120.0}}, 30)
        + rows("B", 0, {"hr": {0: 80.0, 25: 82.0}, "sbp": {20: 120.0}}, 40)
        + rows("C", 0, {"hr": {0: 80.0, 15: 81.0}, "sbp": {}}, 30)
        + rows("D", 1, {"hr": {0: 80.0}, "sbp": {0: 110.0}}, 20),
        schema_overrides={"hr": pl.Float64, "sbp": pl.Float64, LABEL_COL: pl.Int8},
    )
    rulesets = {"TOY": ["hr", "sbp", "avpu"], "NONE": ["avpu"]}

    present, absent = ews_parameters(rulesets, cohort.columns)
    assert present == {"TOY": ["hr", "sbp"]}, present
    assert absent == {"TOY": ["avpu"], "NONE": ["avpu"]}, absent

    pp = completion_times(cohort, present, fresh_min=15)
    got = {r[ID_COL]: r for r in pp.rows(named=True)}
    assert [got[p]["ews_TOY"] for p in "ABCD"] == [10, 20, None, 0], pp
    assert [got[p]["ews_TOY_fresh15"] for p in "ABCD"] == [10, 25, None, 0], pp
    assert [got[p]["first_sbp"] for p in "ABCD"] == [10, 20, None, 0], pp
    assert [got[p][FOLLOW_COL] for p in "ABCD"] == [30, 40, 30, 20], pp

    long = to_long(pp)
    curves = completion_curves(long)
    toy = curves.filter((pl.col(GROUP_COL) == ALL_GROUP) & (pl.col("item") == "ews_TOY")).sort("t")
    # t=0: 4 at risk, D completes -> 1/4; t=10: 3 at risk, A -> 1 - 3/4*2/3 = 1/2;
    # t=20: 2 at risk, B -> 1 - 1/2*1/2 = 3/4; t=30: C censored, no event -> stays 3/4
    assert toy["at_risk"].to_list() == [4, 3, 2, 1], toy
    assert [round(x, 4) for x in toy["complete_share"]] == [0.25, 0.5, 0.75, 0.75], toy

    summary = completion_summary(long, curves)
    row = summary.filter((pl.col(GROUP_COL) == ALL_GROUP) & (pl.col("item") == "ews_TOY")).row(0, named=True)
    assert row["complete_by_end"] == 0.75 and row["km_median_min"] == 10, row
    assert row["km_q25_min"] == 0 and row["km_q75_min"] == 20, row
    # S = 0.75 on [0,10), 0.5 on [10,20), 0.25 on [20,60] -> 7.5 + 5 + 10
    assert abs(row["rmst60_incomplete_min"] - 22.5) < 1e-9, row
    # completers A, B, D at 10, 20, 0
    assert row["completers_median_min"] == 10 and row["completers_mean_min"] == 10, row
    assert row["at_5min"] == 0.25 and row["at_15min"] == 0.5 and row["at_60min"] == 0.75, row
    pos = summary.filter((pl.col(GROUP_COL) == "label=1") & (pl.col("item") == "ews_TOY")).row(0, named=True)
    assert pos["patients"] == 2 and pos["at_10min"] == 1.0, pos

    record = run_completeness(cohort, rulesets, tmp_path, fresh_min=15, title="toy")
    assert all((tmp_path / f).exists() for f in record["files"]), record
    assert record["absent_parameters"] == {"TOY": ["avpu"], "NONE": ["avpu"]}, record
