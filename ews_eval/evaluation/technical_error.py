import polars as pl

from ews_eval.data.contract import CLOCK_COL, ID_COL

# unimputed = `none` + no strategy, a fixed target for every arm.
# matched    = `none` + the same strategy, so only the synthetic mask differs.
REFERENCES = ("unimputed", "matched")

# Parameter targets are measured against `unimputed` only, so they appear once.
# An imputer cannot touch a masked cell (it was observed, imputers fill nulls), but a gap
# strategy fills the *sub-score*, and for a value the ruleset cannot band (rr 13.5) both
# sides run the same fill on the same NaN:
#     matched ref: observed 13.5 -> NaN -> assume-normal -> 0
#     ablated:     masked        -> NaN -> assume-normal -> 0    error = 0
# Nothing was reconstructed, yet the cell books a perfect reconstruction - 45,368 free
# zero-error cells on the full run, all of them in the gap-strategy arms. `reference` is
# therefore a score-only axis.
PARAM_REFERENCE = "unimputed"

REF_COL = "reference"
LEVEL_COL = "level"
TARGET_COL = "target"

METRIC_COLS = [
    REF_COL,
    LEVEL_COL,
    TARGET_COL,
    "n_patients",
    "n_patients_covered",
    "n_masked",
    "n_reference",
    "n_covered",
    "coverage",
    "bias",
    "mae",
    "rmse",
]

# The spread of the same errors over whatever population the level pools. Same five
# columns on both levels, because `level` already says which distribution was quantiled:
# `row` takes them over the masked cells, `trajectory` over the per-patient metrics. They
# are the only view of how unevenly an arm fails - a mean MAE of 0.4 with a p99 of 6 is
# not the same result as a mean of 0.4 with a p99 of 0.5, and the mean cannot tell them
# apart - and the two levels disagree about *what* is uneven: `row` p99 is the worst
# masked cell, `trajectory` p99 the worst patient.
SPREAD_COLS = [
    "mae_p50",
    "mae_p90",
    "mae_p99",
    "bias_p10",
    "bias_p90",
]

# Column prefixes of the joined wide frame - three values per target have to coexist in it.
_MASK_P = "m_"
_ABL_P = "a_"

# Columns of the long frame every level aggregates over.
_REF_VAL = "_ref"
_ABL_VAL = "_abl"

# Signed error and the two conditions a cell has to meet to carry one. A null on either
# side makes `_ERR` null, every aggregation skips it, and the counts are what tell the
# reader how many cells that was and which side dropped them.
_ERR = pl.col(_ABL_VAL) - pl.col(_REF_VAL)
_HAS_REF = pl.col(_REF_VAL).is_not_null()
_COVERED = _HAS_REF & pl.col(_ABL_VAL).is_not_null()


def _ref_p(reference: str) -> str:
    return f"r_{reference}_"


def targets(features: list[str], score_cols: dict[str, str]) -> dict[str, str]:
    """Every quantity the error is measured on -> its column in a scored frame.

    A parameter's target name *is* its column name, because batch_score wrote the sub-score
    back over the vital. A score is named separately (`total`) because its column carries
    the ruleset name.
    """
    return {**{feature: feature for feature in features}, **score_cols}


def _prefix_col_names(lf: pl.LazyFrame, cols: dict[str, str], prefix: str) -> pl.LazyFrame:
    """Keep the join keys and the targets, prefixed so three frames can sit side by side."""
    return lf.select(
        pl.col(ID_COL),
        pl.col(CLOCK_COL),
        *[pl.col(source).alias(f"{prefix}{name}") for name, source in cols.items()],
    )


def align_ablation(
    mask_lf: pl.LazyFrame,
    references: dict[str, pl.LazyFrame],
    ablated: pl.LazyFrame,
    features: list[str],
    score_cols: dict[str, str],
) -> pl.DataFrame:
    """Put mask, ablated score and every reference score on one row.

    Args:
        mask_lf: the mask frame of this (cohort, mask, feature set) - one row per
            (patient, clock) of the whole cohort, one boolean column per vital.
        references: reference name -> its scored frame, e.g. {"unimputed": ..., "matched": ...}.
        ablated: the scored frame of the masked run.
        features: the parameters that were actually masked.
        score_cols: target name -> score column, e.g. {"total": "NEWS_total_score"}.

    Returns:
        One row per (patient, clock) that has at least one masked parameter, carrying per
        target the mask flag, the ablated value and one value per reference. Materialised,
        because every level below reads it again.
    """
    cols = targets(features, score_cols)

    masked_rows = (
        mask_lf.select([ID_COL, CLOCK_COL, *features])
        .filter(pl.any_horizontal(pl.col(features)))
        .rename({feature: f"{_MASK_P}{feature}" for feature in features})
    )

    aligned = masked_rows.join(
        _prefix_col_names(ablated, cols, _ABL_P), on=[ID_COL, CLOCK_COL], how="inner"
    )
    for reference, ref_lf in references.items():
        aligned = aligned.join(
            _prefix_col_names(ref_lf, cols, _ref_p(reference)), on=[ID_COL, CLOCK_COL], how="inner"
        )

    return aligned.drop(CLOCK_COL).collect(engine="streaming")


def _long(
    aligned: pl.DataFrame, reference: str, features: list[str], score_cols: dict[str, str]
) -> pl.LazyFrame:
    """(patient, target, ref, abl), one row per cell the error is defined on.

    Example: 
        pid  target  ref  abl
        p1   hr      2.0  3.0  <- here the masked-and-mitigated value is +1 (too high)
        p1   total   4.0  5.0   <- here the total is also +1 
    """
    prefix = _ref_p(reference)
    lf = aligned.lazy()

    def part(name: str, masked_only: bool) -> pl.LazyFrame:
        rows = lf.filter(pl.col(f"{_MASK_P}{name}")) if masked_only else lf
        return rows.select(
            pl.col(ID_COL),
            pl.lit(name, dtype=pl.String).alias(TARGET_COL),
            pl.col(f"{prefix}{name}").alias(_REF_VAL),
            pl.col(f"{_ABL_P}{name}").alias(_ABL_VAL),
        )

    return pl.concat(
        # a parameter is measured on its own masked cells; a score on every row of
        # `aligned`, which is exactly "the row had at least one masked parameter"
        [part(feature, masked_only=True) for feature in features]
        + [part(name, masked_only=False) for name in score_cols]
    )


def _cell_aggs() -> list[pl.Expr]:
    """Counts and the three errors, over the cells where both sides are present."""
    return [
        pl.len().cast(pl.Int64).alias("n_masked"),
        _HAS_REF.sum().cast(pl.Int64).alias("n_reference"),
        _COVERED.sum().cast(pl.Int64).alias("n_covered"),
        _ERR.mean().alias("bias"),
        _ERR.abs().mean().alias("mae"),
        _ERR.pow(2).mean().sqrt().alias("rmse"),
    ]


def _spread_aggs(magnitude: pl.Expr, signed: pl.Expr) -> list[pl.Expr]:
    """`SPREAD_COLS` over whichever distribution the caller hands in.

    `_pooled` passes the cell errors, `_per_patient` the per-patient metrics.
    """
    return [
        magnitude.quantile(0.50).alias("mae_p50"),
        magnitude.quantile(0.90).alias("mae_p90"),
        magnitude.quantile(0.99).alias("mae_p99"),
        signed.quantile(0.10).alias("bias_p10"),
        signed.quantile(0.90).alias("bias_p90"),
    ]


def _pooled(long: pl.LazyFrame) -> pl.LazyFrame:
    """Observation-weighted: every masked cell counts once, patient boundaries ignored."""
    return long.group_by(TARGET_COL).agg(
        pl.col(ID_COL).n_unique().cast(pl.Int64).alias("n_patients"),
        pl.col(ID_COL).filter(_COVERED).n_unique().cast(pl.Int64).alias("n_patients_covered"),
        *_cell_aggs(),
        *_spread_aggs(_ERR.abs(), _ERR),
    )


def _per_patient(long: pl.LazyFrame) -> pl.LazyFrame:
    """Patient-weighted: the metric per trajectory, then the mean over trajectories.

    RMSE here is the mean of each patient's RMSE, not the RMSE of the pooled residuals -
    that is what "trajectory-level" means and the two are not equal. A patient whose cells
    are all uncovered contributes nulls, drops out of every mean, and is counted in
    `n_patients` but not in `n_patients_covered`.
    """
    return (
        long.group_by([TARGET_COL, ID_COL])
        .agg(*_cell_aggs())
        .group_by(TARGET_COL)
        .agg(
            pl.len().cast(pl.Int64).alias("n_patients"),
            (pl.col("n_covered") > 0).sum().cast(pl.Int64).alias("n_patients_covered"),
            pl.col("n_masked").sum().alias("n_masked"),
            pl.col("n_reference").sum().alias("n_reference"),
            pl.col("n_covered").sum().alias("n_covered"),
            pl.col("bias").mean().alias("bias"),
            pl.col("mae").mean().alias("mae"),
            pl.col("rmse").mean().alias("rmse"),
            *_spread_aggs(pl.col("mae"), pl.col("bias")),
        )
    )


def technical_metrics(
    aligned: pl.DataFrame,
    references: list[str],
    features: list[str],
    score_cols: dict[str, str],
) -> pl.DataFrame:
    """One row per (reference, level, target).

    Args:
        aligned: the output of `align_ablation`.
        references: the reference names present in `aligned`.
        features: the parameters that were masked.
        score_cols: target name -> score column, as passed to `align_ablation`.

    Returns:
        long-form DataFrame with the columns in `METRIC_COLS` + `SPREAD_COLS`.
    """
    param_ref = PARAM_REFERENCE if PARAM_REFERENCE in references else references[0]

    frames = []
    for reference in references:
        # one reference at a time: the long frame is several times `aligned` in rows, and
        # there is no reason to hold two of them at once. Parameters ride along with
        # `param_ref` only - see PARAM_REFERENCE.
        long = _long(
            aligned, reference, features if reference == param_ref else [], score_cols
        )
        # how the error is pooled: `row` weights every masked cell equally, `trajectory`
        # weights every patient equally - a 2-hour transport must not outvote twenty short ones
        plans = {"row": _pooled(long), "trajectory": _per_patient(long)}
        for level, frame in zip(plans, pl.collect_all(list(plans.values()))):
            frames.append(
                frame.with_columns(
                    pl.lit(reference, dtype=pl.String).alias(REF_COL),
                    pl.lit(level, dtype=pl.String).alias(LEVEL_COL),
                )
            )

    return (
        pl.concat(frames, how="diagonal")
        .with_columns(
            coverage=pl.when(pl.col("n_reference") > 0)
            .then(pl.col("n_covered") / pl.col("n_reference"))
            .otherwise(None)
        )
        .select(METRIC_COLS + SPREAD_COLS)
        .sort([REF_COL, LEVEL_COL, TARGET_COL])
    )


def technical_error(
    mask_lf: pl.LazyFrame,
    references: dict[str, pl.LazyFrame],
    ablated: pl.LazyFrame,
    features: list[str],
    score_cols: dict[str, str],
) -> pl.DataFrame:
    """`align_ablation` then `technical_metrics` - what the stage calls."""
    aligned = align_ablation(mask_lf, references, ablated, features, score_cols)
    return technical_metrics(aligned, list(references), features, score_cols)
