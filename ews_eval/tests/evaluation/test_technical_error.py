from datetime import datetime

import numpy as np
import polars as pl

from ews_eval.data.contract import CLOCK_COL, ID_COL
from ews_eval.evaluation.technical_error import (
    LEVEL_COL,
    PARAM_REFERENCE,
    REF_COL,
    SPREAD_COLS,
    TARGET_COL,
    align_ablation,
    technical_error,
    technical_metrics,
)


def test_technical_error():
    # Three patients on a 5-minute grid with deliberately unequal masked-cell counts - if
    # the row and trajectory levels ever agree here, one of them is not doing its job.
    #
    #   p1  t=0,5,10,15   hr masked at 5 and 15, rr masked at 0 and 10
    #   p2  t=0,5         hr masked at 5, rr masked at 5, o2sat masked at 0
    #   p3  t=0,5,10      hr masked at 10
    #
    # Three ways a masked cell can fail to carry an error, one of each:
    #   p1@0  rr     the strategy produced nothing       -> masked, has reference, uncovered
    #   p2@5  rr     the reference itself is unscoreable -> masked, no reference
    #   p2@0  o2sat  the only cell of its target is null -> coverage 0, null metrics
    T0 = datetime(2024, 1, 1, 0, 0)
    rows = [
        # (pid, minute, m_hr, m_rr, m_o2, r_hr, a_hr, r_rr, a_rr, r_o2, a_o2, r_tot, a_tot)
        ("p1",  0, False,  True, False, 0.0, 0.0,  1.0, None, 0.0, 0.0, 3.0, 2.0),
        ("p1",  5,  True, False, False, 2.0, 3.0,  0.0,  0.0, 0.0, 0.0, 4.0, 5.0),
        ("p1", 10, False,  True, False, 1.0, 1.0,  0.0,  2.0, 0.0, 0.0, 2.0, 4.0),
        ("p1", 15,  True, False, False, 3.0, 1.0,  1.0,  1.0, 0.0, 0.0, 5.0, 3.0),
        ("p2",  0, False, False,  True, 1.0, 1.0,  0.0,  0.0, 2.0, None, 3.0, None),
        # a_rr 0.0 is what a gap strategy puts there, and `matched` fills the reference
        # with the same 0.0 - the free zero error the PARAM_REFERENCE rule exists to avoid
        ("p2",  5,  True,  True, False, 0.0, 2.0, None,  0.0, 0.0, 0.0, 1.0, 3.0),
        ("p3",  0, False, False, False, 1.0, 1.0,  0.0,  0.0, 0.0, 0.0, 1.0, 1.0),
        ("p3",  5, False, False, False, 2.0, 2.0,  0.0,  0.0, 0.0, 0.0, 2.0, 2.0),
        ("p3", 10,  True, False, False, 1.0, 1.0,  0.0,  0.0, 0.0, 0.0, 1.0, 1.0),
    ]
    cols = ["pid", "minute", "m_hr", "m_rr", "m_o2sat",
            "r_hr", "a_hr", "r_rr", "a_rr", "r_o2sat", "a_o2sat", "r_tot", "a_tot"]
    raw = pl.DataFrame(rows, schema=cols, orient="row").with_columns(
        pl.col("pid").alias(ID_COL),
        (pl.lit(T0) + pl.duration(minutes=pl.col("minute"))).alias(CLOCK_COL),
    )

    FEATURES = ["hr", "rr", "o2sat"]
    SCORE_COLS = {"total": "EWS_total_score"}

    mask = raw.select(
        ID_COL, CLOCK_COL, *[pl.col(f"m_{f}").alias(f) for f in FEATURES]
    ).lazy()
    ablated = raw.select(
        ID_COL, CLOCK_COL,
        *[pl.col(f"a_{f}").alias(f) for f in FEATURES],
        pl.col("a_tot").alias("EWS_total_score"),
    ).lazy()
    unimputed = raw.select(
        ID_COL, CLOCK_COL,
        *[pl.col(f"r_{f}").alias(f) for f in FEATURES],
        pl.col("r_tot").alias("EWS_total_score"),
    ).lazy()
    # `matched` carries a gap strategy: it fills the total, and - the trap - it also fills
    # p2@5's unscoreable rr sub-score with 0.0, which is exactly what the ablated frame
    # holds there. Measuring rr against this reference would book a free zero error.
    matched = raw.select(
        ID_COL, CLOCK_COL,
        *[pl.col(f"r_{f}").fill_null(0.0).alias(f) for f in FEATURES],
        (pl.col("r_tot") + 1.0).alias("EWS_total_score"),
    ).lazy()

    metrics = technical_error(
        mask, {"unimputed": unimputed, "matched": matched}, ablated, FEATURES, SCORE_COLS
    )

    def got(level: str, target: str, reference: str = "unimputed") -> dict:
        sub = metrics.filter(
            (pl.col(LEVEL_COL) == level)
            & (pl.col(TARGET_COL) == target)
            & (pl.col(REF_COL) == reference)
        )
        assert sub.height == 1, f"{level}/{target}/{reference} -> {sub.height} rows"
        return sub.row(0, named=True)

    def close(a, b, what: str) -> None:
        assert a is not None and abs(a - b) < 1e-12, f"{what}: {a} != {b}"

    # ---------------------------------------------------------------------------------
    # 1. row level against numpy, on the masked cells only
    # ---------------------------------------------------------------------------------
    hr_err = np.array([3 - 2, 1 - 3, 2 - 0, 1 - 1], dtype=float)  # p1@5, p1@15, p2@5, p3@10
    row_hr = got("row", "hr")
    close(row_hr["bias"], hr_err.mean(), "row hr bias")
    close(row_hr["mae"], np.abs(hr_err).mean(), "row hr mae")
    close(row_hr["rmse"], np.sqrt((hr_err**2).mean()), "row hr rmse")
    assert (row_hr["n_masked"], row_hr["n_covered"], row_hr["n_patients"]) == (4, 4, 3)
    # the unmasked hr cells carry errors too (p1@0 is 0-0, p3@5 is 2-2); if any of them
    # leaked in, n_masked would be 9 rather than 4
    close(row_hr["bias"], 0.25, "row hr bias (hardcoded)")
    close(row_hr["mae"], 1.25, "row hr mae (hardcoded)")

    # ---------------------------------------------------------------------------------
    # 2. trajectory level is patient-weighted, and differs from the pooled one
    # ---------------------------------------------------------------------------------
    per_patient = [np.array([1.0, -2.0]), np.array([2.0]), np.array([0.0])]  # p1, p2, p3
    traj_hr = got("trajectory", "hr")
    close(traj_hr["bias"], np.mean([e.mean() for e in per_patient]), "traj hr bias")
    close(traj_hr["mae"], np.mean([np.abs(e).mean() for e in per_patient]), "traj hr mae")
    close(traj_hr["rmse"], np.mean([np.sqrt((e**2).mean()) for e in per_patient]), "traj hr rmse")
    assert abs(traj_hr["bias"] - row_hr["bias"]) > 1e-6, (
        "trajectory and row level agree - patient weighting is not being applied"
    )
    # mean of per-patient RMSE, not the pooled RMSE
    assert abs(traj_hr["rmse"] - row_hr["rmse"]) > 1e-6, "trajectory RMSE was pooled"

    # ---------------------------------------------------------------------------------
    # 3. coverage, and what a strategy that declines to answer looks like
    # ---------------------------------------------------------------------------------
    # rr: p1@0 the strategy declined, p1@10 is 2 vs 0, p2@5 the reference is unscoreable
    row_rr = got("row", "rr")
    assert (row_rr["n_masked"], row_rr["n_reference"], row_rr["n_covered"]) == (3, 2, 1), row_rr
    close(row_rr["coverage"], 0.5, "rr coverage is over the measurable cells")
    assert abs(row_rr["coverage"] - 1 / 3) > 1e-9, (
        "coverage was divided by n_masked - a cell the reference could not score is being "
        "charged to the strategy"
    )
    close(row_rr["mae"], 2.0, "rr mae over the covered cell only")
    assert row_rr["n_patients"] == 2 and row_rr["n_patients_covered"] == 1, row_rr

    row_o2 = got("row", "o2sat")  # the single masked cell is null on the ablated side
    assert (row_o2["n_masked"], row_o2["n_reference"], row_o2["n_covered"]) == (1, 1, 0), row_o2
    close(row_o2["coverage"], 0.0, "o2sat coverage")
    assert row_o2["mae"] is None, f"coverage 0 must give a null mae, got {row_o2['mae']}"
    assert row_o2["n_patients"] == 1 and row_o2["n_patients_covered"] == 0, row_o2

    # ---------------------------------------------------------------------------------
    # 4. `reference` is a score-only axis: parameters ride with PARAM_REFERENCE alone
    # ---------------------------------------------------------------------------------
    param_refs = metrics.filter(pl.col(TARGET_COL).is_in(FEATURES))[REF_COL].unique().to_list()
    assert param_refs == [PARAM_REFERENCE], f"parameters emitted under {param_refs}"

    score_refs = sorted(
        metrics.filter(pl.col(TARGET_COL).is_in(list(SCORE_COLS)))[REF_COL].unique().to_list()
    )
    assert score_refs == ["matched", "unimputed"], f"scores emitted under {score_refs}"

    tot_u, tot_m = got("row", "total", "unimputed"), got("row", "total", "matched")
    close(tot_u["bias"] - tot_m["bias"], 1.0, "the two references must differ on the total")

    # and the reason it matters: measuring rr against the gap-strategy reference would
    # rescue p2@5, whose observed value the ruleset could not band, with a free zero error
    wrong = technical_metrics(
        align_ablation(mask, {"matched": matched}, ablated, FEATURES, SCORE_COLS),
        ["matched"], FEATURES, SCORE_COLS,
    )
    rr_wrong = wrong.filter((pl.col(LEVEL_COL) == "row") & (pl.col(TARGET_COL) == "rr")).row(
        0, named=True
    )
    assert (rr_wrong["n_reference"], rr_wrong["n_covered"]) == (3, 2), rr_wrong
    close(rr_wrong["mae"], 1.0, "the distorted rr mae")
    close(row_rr["mae"], 2.0, "the correct rr mae")

    # ---------------------------------------------------------------------------------
    # 5. the score is measured on every row that lost a parameter, not on masked cells
    # ---------------------------------------------------------------------------------
    # seven of the nine rows carry at least one masked parameter; p3@0 and p3@5 do not
    row_total = got("row", "total")
    assert row_total["n_masked"] == 7, row_total
    assert row_total["n_patients"] == 3, row_total

    # ---------------------------------------------------------------------------------
    # 6. both levels carry a spread, over their own population
    # ---------------------------------------------------------------------------------
    for row in metrics.iter_rows(named=True):
        where = f"{row[REF_COL]}/{row[LEVEL_COL]}/{row[TARGET_COL]}"
        if row["n_covered"] == 0:  # nothing to quantile, same as the mean
            assert all(row[col] is None for col in SPREAD_COLS), f"{where} quantiled nothing"
            continue
        assert all(row[col] is not None for col in SPREAD_COLS), f"{where} has no spread"
        assert row["mae_p50"] <= row["mae_p90"] <= row["mae_p99"], where
        assert row["bias_p10"] <= row["bias_p90"], where

    # the row level quantiles the cells, the trajectory level the per-patient metrics, so
    # the same column is two different distributions - if they ever match here, one level
    # is quantiling the other's population
    close(row_hr["mae_p99"], np.abs(hr_err).max(), "row hr p99 is the worst masked cell")
    close(traj_hr["mae_p99"], max(np.abs(e).mean() for e in per_patient),
          "trajectory hr p99 is the worst patient")
    assert abs(row_hr["mae_p50"] - traj_hr["mae_p50"]) > 1e-9, (
        "row and trajectory p50 agree - the spread is being taken over the same population"
    )
