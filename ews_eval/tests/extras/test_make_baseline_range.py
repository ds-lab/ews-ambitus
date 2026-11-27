"""Baseline Range: the spread of one metric over the missing-data handling configurations.

Every expected value below is read off `BASE_VALUES` by hand:

    config               auprc  auprc_lift  auroc
    none                 0.10   2.0         0.70
    forward              0.12   2.4         0.72
    running-mean         0.11   2.2         0.66   <- auroc min (both sets)
    linear-extrapolate   0.13   2.6         0.71   <- auprc / lift max without gaps
    norm                 0.09   1.8         0.73   <- auprc / lift min, auroc max without gaps
    assume-worst         0.15   3.0         0.68   <- auprc / lift max (all)
    assume-row-worst     0.14   2.8         0.75   <- auroc max (all)
"""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.extras.make_baseline_range import baseline_range

SCHEMA = {
    "offset_min": pl.Int64,
    "ews_model": pl.String,
    "mask_id": pl.String,
    "imputation_strategy": pl.String,
    "gap_strategy": pl.String,
    "score_kind": pl.String,
    "aggregation": pl.String,
    "window": pl.String,
    "cohort": pl.String,
    "auprc": pl.Float64,
    "auprc_lift": pl.Float64,
    "auroc": pl.Float64,
    "prevalence": pl.Float64,
    "n_pos": pl.Int64,
    "n_cohort": pl.Int64,
}

# How each handling configuration looks in metrics.parquet: no strategy is a null, as Stage B
# writes it, in every row and not only for triage.
CONFIG_COLUMNS = {
    "none": {},
    "forward": {"imputation_strategy": "forward"},
    "running-mean": {"imputation_strategy": "running-mean"},
    "linear-extrapolate": {"imputation_strategy": "linear-extrapolate"},
    "norm": {"score_kind": "norm"},
    "assume-worst": {"gap_strategy": "assume-worst"},
    "assume-row-worst": {"gap_strategy": "assume-row-worst"},
}

METRIC_NAMES = ("auprc", "auprc_lift", "auroc")

# (auprc, auprc_lift, auroc) per configuration - see the module docstring.
BASE_VALUES = {
    "none": (0.10, 2.0, 0.70),
    "forward": (0.12, 2.4, 0.72),
    "running-mean": (0.11, 2.2, 0.66),
    "linear-extrapolate": (0.13, 2.6, 0.71),
    "norm": (0.09, 1.8, 0.73),
    "assume-worst": (0.15, 3.0, 0.68),
    "assume-row-worst": (0.14, 2.8, 0.75),
}


def metric_row(auprc, auprc_lift, auroc, **overrides) -> dict:
    row = {
        "offset_min": 30,
        "ews_model": "NEWS",
        "mask_id": "none",
        "imputation_strategy": None,
        "gap_strategy": None,
        "score_kind": "raw",
        "aggregation": "max",
        "window": EXPANDING_LABEL,
        "cohort": "reaching_end",
        "auprc": auprc,
        "auprc_lift": auprc_lift,
        "auroc": auroc,
        "prevalence": 0.05,
        "n_pos": 50,
        "n_cohort": 1000,
    }
    row.update(overrides)
    return row


def base_rows(values: dict = BASE_VALUES) -> list[dict]:
    return [metric_row(*values[config], **CONFIG_COLUMNS[config]) for config in values]


def frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA)


def result_row(table: pl.DataFrame, config_set: str, metric: str) -> dict:
    selected = table.filter(
        (pl.col("config_set") == config_set) & (pl.col("metric") == metric),
    )
    assert selected.height == 1
    return selected.row(0, named=True)


def test_only_the_seven_configurations_count():
    extra_rows = [
        # assume-normal is not one of the seven
        metric_row(0.99, 9.9, 0.99, gap_strategy="assume-normal"),
        # a crossed imputation x gap row
        metric_row(0.01, 0.1, 0.01, imputation_strategy="forward", gap_strategy="assume-worst"),
        # norm combined with a strategy
        metric_row(0.98, 9.8, 0.98, score_kind="norm", imputation_strategy="forward"),
    ]

    assert_frame_equal(
        baseline_range(frame(base_rows() + extra_rows)),
        baseline_range(frame(base_rows())),
    )


def test_without_gap_drops_both_gap_strategies():
    table = baseline_range(frame(base_rows()))

    all_auprc = result_row(table, "all", "auprc")
    assert all_auprc["n_configs"] == 7
    assert all_auprc["max"] == pytest.approx(0.15)
    assert all_auprc["config_at_max"] == "assume-worst"

    without_gap_auprc = result_row(table, "without_gap", "auprc")
    assert without_gap_auprc["n_configs"] == 5
    assert without_gap_auprc["max"] == pytest.approx(0.13)
    assert without_gap_auprc["config_at_max"] == "linear-extrapolate"

    all_auroc = result_row(table, "all", "auroc")
    assert all_auroc["config_at_max"] == "assume-row-worst"
    without_gap_auroc = result_row(table, "without_gap", "auroc")
    assert without_gap_auroc["config_at_max"] == "norm"


def test_null_strategies_are_read_as_none_outside_triage():
    table = baseline_range(frame(base_rows()))

    row = result_row(table, "all", "auprc")
    assert row["aggregation"] == "max"
    # `none` and `norm` are both null in both strategy columns
    assert row["n_configs"] == 7
    assert row["value_no_handling"] == pytest.approx(0.10)
    assert row["min"] == pytest.approx(0.09)
    assert row["config_at_min"] == "norm"


@pytest.mark.parametrize(
    "config_set, metric, expected_min, config_at_min, expected_max, config_at_max",
    [
        ("all", "auprc", 0.09, "norm", 0.15, "assume-worst"),
        ("all", "auprc_lift", 1.8, "norm", 3.0, "assume-worst"),
        ("all", "auroc", 0.66, "running-mean", 0.75, "assume-row-worst"),
        ("without_gap", "auprc", 0.09, "norm", 0.13, "linear-extrapolate"),
        ("without_gap", "auprc_lift", 1.8, "norm", 2.6, "linear-extrapolate"),
        ("without_gap", "auroc", 0.66, "running-mean", 0.73, "norm"),
    ],
)
def test_min_max_and_range_per_metric(
    config_set,
    metric,
    expected_min,
    config_at_min,
    expected_max,
    config_at_max,
):
    table = baseline_range(frame(base_rows()))

    row = result_row(table, config_set, metric)
    assert row["min"] == pytest.approx(expected_min)
    assert row["config_at_min"] == config_at_min
    assert row["max"] == pytest.approx(expected_max)
    assert row["config_at_max"] == config_at_max
    assert row["range"] == pytest.approx(expected_max - expected_min)
    assert row["value_no_handling"] == pytest.approx(
        BASE_VALUES["none"][METRIC_NAMES.index(metric)]
    )
    assert (row["prevalence"], row["n_pos"], row["n_cohort"]) == (0.05, 50, 1000)


def test_table_has_one_row_per_group_set_and_metric():
    table = baseline_range(frame(base_rows()))

    assert table.height == 2 * 3
    assert table.columns == [
        "ews_model",
        "aggregation",
        "offset_min",
        "config_set",
        "metric",
        "n_configs",
        "value_no_handling",
        "min",
        "config_at_min",
        "max",
        "config_at_max",
        "range",
        "complete_case_value",
        "complete_case_n_cohort",
        "complete_case_n_pos",
        "prevalence",
        "n_pos",
        "n_cohort",
    ]


def test_null_metric_drops_the_configuration_only_for_that_metric():
    values = dict(BASE_VALUES)
    # running-mean is the auroc minimum; gated (null) it must leave only auroc
    values["running-mean"] = (0.11, 2.2, None)

    table = baseline_range(frame(base_rows(values)))

    all_auroc = result_row(table, "all", "auroc")
    assert all_auroc["n_configs"] == 6
    assert all_auroc["min"] == pytest.approx(0.68)
    assert all_auroc["config_at_min"] == "assume-worst"

    without_gap_auroc = result_row(table, "without_gap", "auroc")
    assert without_gap_auroc["n_configs"] == 4
    assert without_gap_auroc["min"] == pytest.approx(0.70)
    assert without_gap_auroc["config_at_min"] == "none"

    assert result_row(table, "all", "auprc")["n_configs"] == 7
    assert result_row(table, "all", "auprc_lift")["n_configs"] == 7
    assert result_row(table, "without_gap", "auprc")["n_configs"] == 5


def test_complete_case_stands_beside_the_range():
    complete_case = metric_row(
        0.01,
        0.2,
        0.99,
        mask_id="full",
        prevalence=0.025,
        n_pos=10,
        n_cohort=400,
    )

    table = baseline_range(frame(base_rows() + [complete_case]))

    for metric, expected_value in [("auprc", 0.01), ("auprc_lift", 0.2), ("auroc", 0.99)]:
        for config_set in ("all", "without_gap"):
            row = result_row(table, config_set, metric)
            assert row["complete_case_value"] == pytest.approx(expected_value)
            assert row["complete_case_n_cohort"] == 400
            assert row["complete_case_n_pos"] == 10
            # context stays that of the `none` mask
            assert (row["prevalence"], row["n_pos"], row["n_cohort"]) == (0.05, 50, 1000)

    # the extreme complete-case values are not part of min / max
    assert result_row(table, "all", "auprc")["min"] == pytest.approx(0.09)
    assert result_row(table, "all", "auroc")["max"] == pytest.approx(0.75)
    assert result_row(table, "all", "auprc")["n_configs"] == 7


def test_complete_case_is_null_without_a_full_row():
    table = baseline_range(frame(base_rows()))

    assert table["complete_case_value"].null_count() == table.height
    assert table["complete_case_n_cohort"].null_count() == table.height
    assert table["complete_case_n_pos"].null_count() == table.height


def test_other_cohort_mcar_masks_and_rolling_windows_are_ignored():
    ignored_rows = [
        metric_row(0.99, 9.9, 0.99, cohort="reaching_t"),
        metric_row(0.01, 0.1, 0.01, mask_id="mcar_20"),
        metric_row(0.98, 9.8, 0.98, window="15m"),
    ]

    assert_frame_equal(
        baseline_range(frame(base_rows() + ignored_rows)),
        baseline_range(frame(base_rows())),
    )


def test_inconsistent_context_within_a_group_stops():
    rows = base_rows()
    rows[1]["n_pos"] = 51

    with pytest.raises(SystemExit, match="n_pos"):
        baseline_range(frame(rows))
