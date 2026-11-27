"""The nested baseline ranges: which arms enter, and the interval over a set of arms."""

import polars as pl

from ews_eval.extras.plotting.make_baseline_range_nested import arms, interval


def metric_row(aggregation, imputation, value, offset=30, ews_model="NEWS", score_kind="raw"):
    return {
        "cohort": "reaching_end",
        "window": "none",  # the expanding window
        "mask_id": "none",
        "ews_model": ews_model,
        "aggregation": aggregation,
        "imputation_strategy": imputation,
        "gap_strategy": None,
        "score_kind": score_kind,
        "offset_min": offset,
        "auroc": value,
    }


def test_arms_keep_the_drawn_aggregations_and_handlings_of_one_ews():
    metrics = pl.DataFrame(
        [
            metric_row("mean", None, 0.70),
            metric_row("mean", "forward", 0.72),
            metric_row("mean", None, 0.71, score_kind="norm"),
            metric_row("triage", None, 0.65),
            # not drawn: another EWS, an aggregation outside the set
            metric_row("mean", None, 0.90, ews_model="MEWS"),
            metric_row("median", None, 0.90),
        ]
    )
    got = arms(metrics, "auroc", "NEWS").sort("value")
    assert got["value"].to_list() == [0.65, 0.70, 0.71, 0.72]
    assert set(got["config"].to_list()) == {"none", "forward", "norm"}


def test_interval_names_the_arm_at_each_end():
    frame = pl.DataFrame(
        {
            "offset_min": [10, 30, 30],
            "aggregation": ["mean", "max", "triage"],
            "config": ["forward", "none", "none"],
            "value": [0.75, 0.80, 0.70],
        }
    )
    got = interval(frame, "tah")
    assert got["tah_min"] == 0.70
    assert got["tah_max"] == 0.80
    assert abs(got["tah_range"] - 0.10) < 1e-12
    assert got["tah_arm_at_min"] == "triage/none@30"
    assert got["tah_arm_at_max"] == "max/none@30"
    assert got["tah_n_arms"] == 3
