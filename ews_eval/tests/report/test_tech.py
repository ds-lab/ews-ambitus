import polars as pl

from ews_eval.evaluation.technical_error import (
    LEVEL_COL,
    PARAM_REFERENCE,
    REF_COL,
    SPREAD_COLS,
    TARGET_COL,
)
from ews_eval.report.tech import (
    ARM_COL,
    ARM_COLS,
    BASELINE_ARM,
    EXCLUDED_TARGETS,
    RANK_METRIC,
    SCORE_TARGETS,
    _LEVEL_ORDER,
    arm_order,
    arm_ranking,
    dimension_values,
    load_tech_metrics,
    summary_table,
    target_order,
)


def test_tech(tmp_path):
    # A miniature tech run: one EWS, two masks, four arms - including the baseline arm
    # whose null strategies `load_tech_metrics` has to fill - and the reference asymmetry
    # that PARAM_REFERENCE creates (parameters ride with `unimputed` only).
    rows = [
        {
            "ews_model": "NEWS",
            "mask_id": mask,
            "imputation_strategy": imputation,
            "gap_strategy": gap,
            REF_COL: reference,
            LEVEL_COL: level,
            TARGET_COL: target,
            "n_patients": 40,
            "n_patients_covered": 38,
            "n_masked": 100,
            "n_reference": 96,
            "n_covered": 90,
            "coverage": 0.9375,
            "bias": -0.25,
            "mae": 0.5 + 0.1 * len(target),
            "rmse": 0.9,
        }
        for mask in ("mcar_10", "block")
        for imputation, gap in ((None, None), ("forward", None), (None, "assume-worst"),
                                ("forward", "assume-worst"))
        for level in ("row", "trajectory")
        for reference, targets in (
            (PARAM_REFERENCE, ("hr", "rr", "total", "total_normalized")),
            ("matched", SCORE_TARGETS),
        )
        for target in targets
    ]
    path = tmp_path / "tech_metrics.parquet"
    pl.DataFrame(rows).with_columns(
        pl.col(col).cast(pl.String) for col in ARM_COLS
    ).write_parquet(path)

    metrics = load_tech_metrics(path)

    # 1. the baseline arm's nulls survived as a groupable label, not as a null, and the
    #    axis is tiered: nothing, then one lever, then both
    arms = arm_order(metrics)
    assert arms[0] == BASELINE_ARM, f"baseline arm is not first: {arms}"
    assert None not in metrics[ARM_COL].to_list(), "an arm label is null"
    assert metrics[ARM_COL].n_unique() == 4, arms
    assert arms == [BASELINE_ARM, "forward / none", "none / assume-worst",
                    "forward / assume-worst"], arms
    # the combination is last even though it sorts first alphabetically
    assert sorted(arms)[0] == "forward / assume-worst", sorted(arms)

    # 2. the spread columns a pre-percentile run lacks are filled in, not refused
    assert all(col in metrics.columns for col in SPREAD_COLS), metrics.columns
    assert metrics[SPREAD_COLS[0]].null_count() == metrics.height

    # 3. the x axis splits, scores last and in SCORE_TARGETS order rather than sorted.
    #    The fixture writes `total_normalized`, as an older run's parquet does - if the
    #    exclusion ever stops firing it reappears as a *parameter*, on the 0-3 ramp, which
    #    is why this asserts against both lists rather than only against `scores`.
    params, scores = target_order(metrics)
    assert params == ["hr", "rr"], params
    assert scores == ["total"], scores
    assert "total_normalized" not in metrics[TARGET_COL].unique().to_list(), (
        f"{EXCLUDED_TARGETS} survived load_tech_metrics"
    )

    # 4. the reference axis is asymmetric - picking `matched` empties the parameter panel,
    #    which is PARAM_REFERENCE showing through and is what the footnotes explain
    matched_params, matched_scores = target_order(metrics.filter(pl.col(REF_COL) == "matched"))
    assert matched_params == [], matched_params
    assert matched_scores == list(SCORE_TARGETS), matched_scores

    # 5. the pins offer their declared order, not the alphabetical one
    values = dimension_values(metrics)
    assert values[LEVEL_COL] == list(_LEVEL_ORDER), values[LEVEL_COL]
    assert values[REF_COL] == [PARAM_REFERENCE, "matched"], values[REF_COL]

    # 6. the summary is the row-level score slice, ranked so the best arm is first
    summary = summary_table(metrics)
    assert summary[LEVEL_COL if LEVEL_COL in summary.columns else TARGET_COL] is not None
    assert set(summary[TARGET_COL].unique()) == set(SCORE_TARGETS), summary
    maes = summary.filter(pl.col(TARGET_COL) == "total")[RANK_METRIC].to_list()
    assert maes == sorted(maes), f"summary is not ranked by {RANK_METRIC}: {maes}"

    # 7. the ranking collapses ews x mask, so an arm appears exactly once
    ranking = arm_ranking(metrics)
    assert ranking.height == metrics[ARM_COL].n_unique(), ranking
    assert ranking["n_combinations"].to_list() == [2, 2, 2, 2], ranking  # two masks, one ews
    maes = ranking[RANK_METRIC].to_list()
    assert maes == sorted(maes), f"ranking is not sorted by {RANK_METRIC}: {maes}"

    # 8. a target this run does not carry gives an empty frame, not a crash - a ruleset
    #    scored without the normalized total is a config choice, not an error
    assert arm_ranking(metrics, target="not_a_target").height == 0
