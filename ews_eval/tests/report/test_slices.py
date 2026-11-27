import polars as pl
import pytest

from ews_eval.evaluation.slicing import ALL
from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.report.slices import (
    Z_95,
    interaction_table,
    level_differences,
    slice_deltas,
    with_level_labels,
)


def test_slices():
    # Two arms (unrepaired, forward) x two slice levels + the whole population, with values
    # chosen so every contrast has a known answer.
    base = {"ews_model": "NEWS", "mask_id": "none", "score_kind": "raw",
            "aggregation": "max", "window": EXPANDING_LABEL}
    rows = []
    for imp, lift in (("none", {"all": 3.0, "low": 4.0, "high": 2.0}),
                      ("forward", {"all": 3.5, "low": 4.1, "high": 3.2})):
        for level, value in lift.items():
            rows.append({
                **base, "imputation_strategy": imp, "gap_strategy": "none",
                "slice_var": ALL if level == "all" else "missing:sbp",
                "slice_level": level, "level_order": 0 if level in ("all", "low") else 2,
                "slice_lo": None if level == "all" else 2.0, "slice_hi": None if level == "all" else 9.0,
                "n": 100, "n_pos": 30, "prevalence": 0.3,
                "auprc_lift": value, "pt_max_lift": 1.0, "auroc": 0.7, "net_benefit_std": 0.1,
            })
    metrics = pl.DataFrame(rows)
    deltas = slice_deltas(metrics).filter(pl.col("metric") == "auprc_lift")

    def get(imp: str, level: str, contrast: str) -> float:
        return deltas.filter(
            (pl.col("imputation_strategy") == imp) & (pl.col("slice_level") == level)
            & (pl.col("contrast") == contrast)
        )["delta"].item()

    assert abs(get("forward", "high", "vs_unrepaired") - (3.2 - 2.0)) < 1e-12
    assert abs(get("forward", "all", "vs_unrepaired") - 0.5) < 1e-12
    # forward gains 1.2 in "high" and 0.5 overall: 0.7 more where sbp is mostly missing
    assert abs(get("forward", "high", "interaction") - 0.7) < 1e-12
    assert abs(get("forward", "low", "interaction") - (0.1 - 0.5)) < 1e-12
    assert get("none", "high", "vs_unrepaired") == 0.0

    top = interaction_table(slice_deltas(metrics))
    assert top.height == 2 and top.row(0, named=True)["slice_level"] == "high", top

    # the triage baseline is a reference, not a repair strategy: never ranked as an interaction,
    # even scored with a gap strategy, which would otherwise read as a gain over plain triage
    triage = pl.concat([
        metrics.filter(pl.col("imputation_strategy") == "none")
        .with_columns(pl.lit("triage").alias("aggregation"), pl.lit(gap).alias("gap_strategy"),
                      pl.col("auprc_lift") + offset)
        for gap, offset in (("none", 0.0), ("assume-worst", 1.0))
    ])
    with_triage = interaction_table(slice_deltas(pl.concat([metrics, triage])))
    assert with_triage.equals(top), with_triage
    labelled = with_level_labels(metrics)
    # a vital's level spans a number of values, not a share
    assert set(labelled["level_label"]) == {"all", "low (2-9 values)", "high (2-9 values)"}


def test_level_differences_against_the_first_level():
    # one arm, one slice variable with three levels: the first is the reference
    base = {
        "ews_model": "NEWS",
        "mask_id": "none",
        "imputation_strategy": "none",
        "gap_strategy": "none",
        "score_kind": "raw",
        "aggregation": "max",
        "window": EXPANDING_LABEL,
        "n": 100,
        "prevalence": 0.3,
        "auprc_lift": 2.0,
        "pt_max_lift": 1.0,
        "net_benefit_std": 0.1,
    }
    levels = [
        # level, order, auroc, its 95% interval
        ("18-39", 0, 0.80, (0.76, 0.84)),
        ("40-64", 1, 0.75, (0.72, 0.78)),
        ("80+", 2, 0.70, (0.62, 0.78)),
    ]
    rows = [
        {
            **base,
            "slice_var": "age",
            "slice_level": level,
            "level_order": order,
            "slice_lo": None,
            "slice_hi": None,
            "n_pos": 30,
            "auroc": auroc,
            "auroc_lo": low,
            "auroc_hi": high,
        }
        for level, order, auroc, (low, high) in levels
    ]
    rows.append({**rows[0], "slice_var": ALL, "slice_level": ALL, "level_order": 0})
    differences = level_differences(pl.DataFrame(rows)).filter(pl.col("metric") == "auroc")

    # the reference itself and the whole population are not compared
    assert differences["slice_level"].to_list() == ["40-64", "80+"]
    assert set(differences["reference_level"]) == {"18-39"}

    oldest = differences.filter(pl.col("slice_level") == "80+").row(0, named=True)
    assert oldest["diff"] == pytest.approx(0.70 - 0.80)
    # independent groups: the standard errors add in quadrature
    standard_error_reference = 0.08 / (2 * Z_95)
    standard_error_oldest = 0.16 / (2 * Z_95)
    half_width = Z_95 * (standard_error_reference**2 + standard_error_oldest**2) ** 0.5
    assert oldest["diff_lo"] == pytest.approx(-0.10 - half_width)
    assert oldest["diff_hi"] == pytest.approx(-0.10 + half_width)

    # a metric without intervals gets a difference, but no interval
    lift = level_differences(pl.DataFrame(rows)).filter(pl.col("metric") == "auprc_lift")
    assert lift["diff"].to_list() == [0.0, 0.0]
    assert lift["diff_lo"].null_count() == lift.height

    # an adult-only cohort has no level 0 for age: the first level it does have is the reference
    shifted = pl.DataFrame(rows).with_columns(
        pl.when(pl.col("slice_var") == "age")
        .then(pl.col("level_order") + 1)
        .otherwise(pl.col("level_order"))
        .alias("level_order")
    )
    assert level_differences(shifted).filter(pl.col("metric") == "auroc").equals(
        differences.with_columns(pl.col("level_order") + 1)
    )


def test_level_differences_use_the_configured_reference():
    def row(level, order, auroc):
        return {
            "ews_model": "NEWS",
            "mask_id": "none",
            "imputation_strategy": "none",
            "gap_strategy": "none",
            "score_kind": "raw",
            "aggregation": "max",
            "window": EXPANDING_LABEL,
            "slice_var": "age",
            "slice_level": level,
            "level_order": order,
            "slice_lo": None,
            "slice_hi": None,
            "n": 100,
            "n_pos": 30,
            "prevalence": 0.3,
            "auprc_lift": 2.0,
            "pt_max_lift": 1.0,
            "auroc": auroc,
            "net_benefit_std": 0.1,
        }

    metrics = pl.DataFrame([row("18-39", 1, 0.80), row("40-64", 2, 0.75), row("65-79", 3, 0.70)])
    got = level_differences(metrics, {"age": "65-79", "sex": "male"}).filter(
        pl.col("metric") == "auroc"
    )
    # 65-79 is the reference; sex is configured but not in the run, and is ignored
    assert got["slice_level"].to_list() == ["18-39", "40-64"]
    assert set(got["reference_level"]) == {"65-79"}
    assert got["diff"].to_list() == pytest.approx([0.10, 0.05])

    # a level the variable does not have is refused
    with pytest.raises(SystemExit, match="has no level '90\\+'"):
        level_differences(metrics, {"age": "90+"})
