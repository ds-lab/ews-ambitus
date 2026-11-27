"""Single arms at T_max: which metric rows count as one of the seven handlings."""

import polars as pl

from ews_eval.extras.plotting.make_single_arm_plots import single_arms


def metric_row(**overrides):
    row = {
        "cohort": "reaching_end",
        "mask_id": "none",
        "window": "none",
        "offset_min": 30,
        "ews_model": "NEWS",
        "aggregation": "mean",
        "imputation_strategy": None,
        "gap_strategy": None,
        "score_kind": "raw",
        "n": 100,
        "n_pos": 10,
        "prevalence": 0.1,
        "auprc": 0.3,
        "auprc_lo": 0.2,
        "auprc_hi": 0.4,
        "auroc": 0.7,
        "auroc_lo": 0.6,
        "auroc_hi": 0.8,
    }
    return {**row, **overrides}


def test_single_arms_keep_the_seven_handlings_at_t_max_on_the_fixed_cohort():
    metrics = pl.DataFrame(
        [
            metric_row(),
            metric_row(imputation_strategy="forward"),
            metric_row(gap_strategy="assume-worst"),
            metric_row(score_kind="norm"),
            # a mixed imputation x gap arm is none of the seven
            metric_row(imputation_strategy="forward", gap_strategy="assume-worst"),
            # an earlier offset, another cohort, a mask, a window: left out
            metric_row(offset_min=10),
            metric_row(cohort="reaching_t"),
            metric_row(mask_id="mcar_10"),
            metric_row(window="15min"),
        ]
    )
    got = single_arms(metrics, dataset="MC-MED", endpoint="icu", run_dir="run")
    assert sorted(got["handling"].to_list()) == [
        "Assume-worst",
        "LOCF",
        "No handling",
        "Normalization",
    ]
    assert got["offset_min"].unique().to_list() == [30]
    assert got["dataset"].unique().to_list() == ["MC-MED"]
