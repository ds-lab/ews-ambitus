import json

import polars as pl
import pytest
import yaml

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.report.runs import (
    NA,
    RANK_METRIC,
    REACHING_END_COHORT,
    dimension_values,
    load_metrics,
    load_run,
    max_offset_table,
    no_skill_levels,
)


def _metrics() -> pl.DataFrame:
    """A miniature Stage B output: two EWS under two masks, as `metrics.parquet` holds it -
    the `full` mask and the baseline arms carry null strategies, not "none"."""
    return pl.DataFrame([
        {
            OFFSET_COL: offset,
            "ews_model": ews,
            "mask_id": mask,
            "imputation_strategy": None if mask == "full" else imputation,
            "gap_strategy": None,
            "score_kind": "raw",
            "aggregation": "mean",
            "window": window,
            "cohort": cohort,
            "n_cohort": 1000,
            "n": 900,
            "coverage": 0.9,
            "n_pos": 12,
            "prevalence": 0.012,
            "net_benefit": 0.004,
            "net_benefit_all": -0.008,
            "nb_threshold": 4.0,
            "ppv_at_fixed_sens": 0.02,
            "thresh_at_fixed_sens": 3.0,
            "ppv_at_fixed_spec": 0.08,
            "thresh_at_fixed_spec": 7.0,
            "auprc": 0.02 + 0.001 * offset + (0.01 if ews == "NEWS" else 0.0),
            "auprc_lift": 1.7 + 0.08 * offset,
            "net_benefit_std": 0.33,
            "pt_max": 0.09,
            "pt_max_lift": 6.9,
            "spec_at_fixed_sens": 0.45,
            "sens_at_fixed_spec": 0.3,
            "auroc": 0.6 + 0.01 * offset,
        }
        for offset in (0, 5, 10)
        for ews in ("NEWS", "MEWS")
        for mask, imputation in (("full", None), ("none", "forward"), ("none", "linear"))
        for window in ("15m", EXPANDING_LABEL)
        for cohort in ("reaching_t", REACHING_END_COHORT)
    ])


def test_load_metrics_makes_the_baseline_groupable(tmp_path):
    path = tmp_path / "metrics.parquet"
    _metrics().write_parquet(path)
    metrics = load_metrics(path)
    # a null drops out of every group_by and legend, so the baseline has to be a label
    assert metrics["imputation_strategy"].null_count() == metrics["gap_strategy"].null_count() == 0
    assert NA in metrics["imputation_strategy"].to_list()


def test_load_metrics_backfills_what_it_can_and_refuses_the_rest(tmp_path):
    path = tmp_path / "metrics.parquet"
    _metrics().drop("pt_max_lift").write_parquet(path)
    lift = load_metrics(path)["pt_max_lift"]
    assert lift.to_list() == pytest.approx([0.09 / 0.012] * lift.len()), "pt_max_lift is pt_max over prevalence"

    # without its inputs the column cannot be rebuilt - an old file is refused, not papered over
    _metrics().drop("pt_max_lift", "pt_max").write_parquet(path)
    with pytest.raises(SystemExit, match="older Stage B"):
        load_metrics(path)
    with pytest.raises(SystemExit, match="No metrics"):
        load_metrics(tmp_path / "missing.parquet")


def test_load_run_reads_the_self_describing_run_dir(tmp_path):
    _metrics().write_parquet(tmp_path / "metrics.parquet")
    (tmp_path / "manifest.json").write_text(json.dumps({"run": "nemsis_full_run/pred_util/x"}))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"dataset": {"name": "nemsis"}}))
    metrics, context = load_run(tmp_path)
    assert metrics.height == _metrics().height
    assert context["run"] == "nemsis_full_run/pred_util/x"
    assert context["config"] == {"dataset": {"name": "nemsis"}}
    assert context["eval_config"] == {}, "a missing eval config reads as empty, not as an error"
    with pytest.raises(SystemExit):
        load_run(tmp_path / "not_a_run")


def test_dimension_values_put_the_declared_order_first():
    metrics = _metrics().with_columns(pl.col(c).fill_null(NA) for c in ("imputation_strategy", "gap_strategy"))
    values = dimension_values(metrics)
    assert values["ews_model"] == ["MEWS", "NEWS"], "unknown values fall back to sorted"
    assert values["mask_id"] == ["full", "none"]
    assert values["imputation_strategy"] == [NA, "forward", "linear"], "the baseline comes first"
    assert values["window"] == [EXPANDING_LABEL, "15m"]
    assert values["cohort"] == [REACHING_END_COHORT, "reaching_t"]


def test_max_offset_table():
    table = max_offset_table(_metrics())
    assert set(table[OFFSET_COL]) == {10}, "the table is read at the largest offset"
    assert "cohort" not in table.columns, "only reaching_end survives, so the column is dropped"
    assert set(table["window"]) == {EXPANDING_LABEL}
    assert table[RANK_METRIC].to_list() == sorted(table[RANK_METRIC].to_list(), reverse=True)
    with pytest.raises(SystemExit, match=EXPANDING_LABEL):
        max_offset_table(_metrics().filter(pl.col("window") != EXPANDING_LABEL))


def test_no_skill_levels_follow_the_operating_points():
    levels = no_skill_levels({"operating_points": {"fixed_specificity": 0.9, "fixed_sensitivity": 0.8}})
    assert levels["sens_at_fixed_spec"] == pytest.approx(0.1)
    assert levels["spec_at_fixed_sens"] == pytest.approx(0.2)
    assert levels["auroc"] == 0.5 and levels["auprc_lift"] == 1.0
    assert levels["auprc"] is None, "the AUPRC baseline is the prevalence, a curve rather than a constant"

