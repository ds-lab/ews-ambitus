"""Stage C data layer for a slice run: read it, label it, derive the per-slice contrasts.

Pure polars, like runs.py - the page itself lives in slices_html.py.

A slice run (`stage_b_slices`) evaluates every arm at one offset, once for the whole
population (`slice_var == "all"`) and once per level of every slice variable. Three
comparisons are read off those rows by subtraction:

    vs_reference    metric(arm, level) - metric(arm, reference level)
                    how this group fares against its variable's reference group, same arm;
                    with a 95% interval (`level_differences`) - two levels are different
                    patients, so their intervals combine
    vs_unrepaired   metric(arm, level) - metric(unrepaired arm, level)
                    what the repair strategy buys within this group
    interaction     vs_unrepaired(level) - vs_unrepaired(all)
                    whether it buys more here than it does overall

The two repair comparisons are point estimates: two arms of one slice are the same
patients, so overlapping intervals are no test of the difference between them - that takes
a paired resample, which this stage does not run.
"""
import json
from pathlib import Path

import polars as pl
import yaml

from ews_eval.evaluation.slicing import (
    ALL,
    LENGTH_VAR,
    MISSING_PREFIX,
    NEVER,
    OCCASION_PREFIX,
    UNKNOWN,
    reference_levels,
    slice_var_rank,
)
from ews_eval.evaluation.triage import TRIAGE_AGG
from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.report.runs import NA

SLICE_METRICS = "slice_metrics.parquet"
SLICE_MARKER = "slice_var"  # the column that tells a slice run from the other two kinds

# Prevalence-free on purpose. Every slice has its own base rate, so the raw AUPRC or p_t max
# of two slices differ by construction; these can be compared across slices.
SLICE_METRIC_CHOICES = ("auprc_lift", "pt_max_lift", "auroc", "net_benefit_std")
RANK_METRIC = "auprc_lift"

ARM_COLS = ["imputation_strategy", "gap_strategy"]
# everything that identifies a row apart from the repair arm and the slice
BASE_FACETS = ["ews_model", "mask_id", "score_kind", "aggregation", "window"]
FACETS = ["ews_model", "mask_id", *ARM_COLS, "score_kind", "aggregation", "window"]
LEVEL_COLS = ["slice_var", "slice_level", "level_order", "slice_lo", "slice_hi"]
CONTEXT_COLS = ["n", "n_pos", "prevalence"]

REQUIRED_COLS = [*FACETS, *LEVEL_COLS, *CONTEXT_COLS, *SLICE_METRIC_CHOICES]


def load_slice_metrics(path: str | Path) -> pl.DataFrame:
    """Read a `slice_metrics.parquet`, with the unrepaired arm spelled "none".

    The strategy columns hold nulls for the baseline, and a null drops out of every join
    the contrasts are built from - the same normalisation `report.load_metrics` does.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"No slice metrics at {path} - run stage_b_slices for this config first.")
    metrics = pl.read_parquet(path)
    missing = [col for col in REQUIRED_COLS if col not in metrics.columns]
    if missing:
        raise SystemExit(f"{path} is missing {missing} - re-run stage_b_slices to regenerate it.")
    return metrics.with_columns(pl.col(col).fill_null(NA) for col in ARM_COLS)


def load_slice_run(run_dir: str | Path) -> tuple[pl.DataFrame, dict]:
    """The metrics of a slice run plus the context the report header needs."""
    run_dir = Path(run_dir)
    metrics = load_slice_metrics(run_dir / SLICE_METRICS)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    def read_yaml(name: str) -> dict:
        path = run_dir / name
        return yaml.safe_load(path.read_text()) if path.exists() else {}

    eval_config = read_yaml("eval_config.yaml")
    slices_cfg = (eval_config.get("evaluation") or {}).get("slices")
    return metrics, {
        "run": manifest.get("run", run_dir.name),
        "config": read_yaml("config.yaml"),
        "eval_config": eval_config,
        "manifest": manifest,
        # what each slice variable's groups are compared with - see `level_differences`
        "reference_levels": reference_levels(slices_cfg),
    }


def level_label(var: str, level: str, lo: float | None, hi: float | None) -> str:
    """A level as the reader needs it: its name and the range of values it spans."""
    if var == ALL:
        return ALL
    if level in (NEVER, UNKNOWN) or lo is None or hi is None:
        return level
    if var.startswith(MISSING_PREFIX):
        # the bounds of a vital's level are numbers of values in [t0, t0+T]
        span = f"{lo:.0f}" if lo == hi else f"{lo:.0f}-{hi:.0f}"
        return f"{level} ({span} values)"
    if var.startswith(OCCASION_PREFIX):
        span = f"{lo:.0%}" if round(lo, 2) == round(hi, 2) else f"{lo:.0%}-{hi:.0%}"
        return f"{level} ({span} missing per occasion)"
    if var == LENGTH_VAR:
        return f"{level} ({lo:.0f}-{hi:.0f} min)"
    return level


def with_level_labels(metrics: pl.DataFrame) -> pl.DataFrame:
    """Add `level_label` and `row_rank`, the order the page lists the levels in."""
    levels = metrics.select(LEVEL_COLS).unique()
    order = sorted(levels["slice_var"].unique().to_list(), key=slice_var_rank)
    var_index = {var: i for i, var in enumerate(order)}
    labelled = levels.with_columns(
        pl.Series("level_label", [level_label(*row) for row in
                                  levels.select("slice_var", "slice_level", "slice_lo", "slice_hi").rows()],
                  dtype=pl.String),
        pl.Series("row_rank", [var_index[var] * 1000 + rank for var, rank in
                               levels.select("slice_var", "level_order").rows()],
                  dtype=pl.Int64),
    )
    return metrics.join(labelled, on=LEVEL_COLS, how="left", nulls_equal=True)


def _ordered(df: pl.DataFrame) -> pl.DataFrame:
    """Sort by the facets, then the slices in their reading order."""
    order = sorted(df["slice_var"].unique().to_list(), key=slice_var_rank)
    return (
        df.with_columns(pl.col("slice_var").replace_strict(
            {var: i for i, var in enumerate(order)}, return_dtype=pl.Int32).alias("_rank"))
        .sort([*FACETS, "_rank", "level_order"])
        .drop("_rank")
    )


def _headline_window(df: pl.DataFrame) -> pl.DataFrame:
    """The expanding window where the run has it - the one the bootstrap brackets."""
    expanding = df.filter(pl.col("window") == EXPANDING_LABEL)
    return expanding if expanding.height else df


def slice_deltas(metrics: pl.DataFrame) -> pl.DataFrame:
    """The two repair comparisons of the module docstring, long: one row per (row, metric,
    contrast). The group-vs-reference comparison is `level_differences`."""
    long = metrics.unpivot(
        on=list(SLICE_METRIC_CHOICES),
        index=[*FACETS, *LEVEL_COLS, "n_pos"],
        variable_name="metric",
        value_name="value",
    )
    level_key = ["slice_var", "slice_level"]

    unrepaired = long.filter(
        (pl.col("imputation_strategy") == NA) & (pl.col("gap_strategy") == NA)
    ).select(*BASE_FACETS, *level_key, "metric", pl.col("value").alias("reference"))

    vs_unrepaired = long.join(
        unrepaired, on=[*BASE_FACETS, *level_key, "metric"], how="inner"
    ).with_columns(pl.lit("vs_unrepaired").alias("contrast"))

    gain = vs_unrepaired.with_columns((pl.col("value") - pl.col("reference")).alias("_gain"))
    gain_overall = gain.filter(pl.col("slice_var") == ALL).select(
        *FACETS, "metric", pl.col("_gain").alias("reference")
    )
    interaction = (
        gain.filter(pl.col("slice_var") != ALL)
        .select(*FACETS, *LEVEL_COLS, "n_pos", "metric", pl.col("_gain").alias("value"))
        .join(gain_overall, on=[*FACETS, "metric"], how="inner")
        .with_columns(pl.lit("interaction").alias("contrast"))
    )

    cols = [*FACETS, *LEVEL_COLS, "n_pos", "metric", "contrast", "value", "reference"]
    return pl.concat([frame.select(cols) for frame in (vs_unrepaired, interaction)]) \
        .with_columns((pl.col("value") - pl.col("reference")).alias("delta"))


def slice_levels_table(metrics: pl.DataFrame) -> pl.DataFrame:
    """Every slice level of every arm, headline window, the comparable metrics + intervals."""
    ci = [f"{m}_{b}" for m in SLICE_METRIC_CHOICES for b in ("lo", "hi") if f"{m}_{b}" in metrics.columns]
    return _ordered(_headline_window(metrics)).select(
        *FACETS, *LEVEL_COLS, *CONTEXT_COLS, *SLICE_METRIC_CHOICES, *ci
    )


Z_95 = 1.959964  # the normal quantile of a two-sided 95% interval


def level_differences(
    metrics: pl.DataFrame,
    references: dict[str, str] | None = None,
) -> pl.DataFrame:
    """Every slice level against its variable's reference level, same arm, with a 95% CI.

    The reference is the level `references` (`slices.reference_levels`) names for the
    variable; for a variable it leaves out, the first level the run has, in reading order
    (the lowest `level_order` - not 0, which an adult-only cohort leaves empty for age):
    female, the youngest age band, the lowest missingness tertile, the shortest
    trajectories. A configured variable the run does not have (sex in NEMSIS) is ignored;
    a configured level the variable does not have is refused.

    Two levels of one slice variable hold different patients, so their bootstrap draws are
    independent and the uncertainty of their difference is the sum of theirs:
    SE = interval width / (2 * 1.96) per level, and difference ± 1.96 * sqrt(SE_level² +
    SE_reference²). That is a normal approximation of the two percentile intervals -
    exploratory, which is all a subgroup comparison here claims. (Against `all` this would
    be wrong: the whole population contains the level.) A level without an interval -
    outside the bootstrapped headline window, or below `min_positives` - gets none.
    """
    rows = _headline_window(metrics).filter(pl.col("slice_var") != ALL)
    long = pl.concat(
        [
            rows.select(
                *FACETS,
                *LEVEL_COLS,
                "n_pos",
                pl.lit(metric).alias("metric"),
                pl.col(metric).alias("value"),
                *(
                    pl.col(f"{metric}_{bound}").alias(bound)
                    if f"{metric}_{bound}" in rows.columns
                    else pl.lit(None, dtype=pl.Float64).alias(bound)
                    for bound in ("lo", "hi")
                ),
            )
            for metric in SLICE_METRIC_CHOICES
        ]
    )
    references = references or {}
    present = rows.select("slice_var", "slice_level").unique()
    for variable, level in references.items():
        levels = present.filter(pl.col("slice_var") == variable)["slice_level"].to_list()
        if levels and level not in levels:
            raise SystemExit(
                f"`slices.reference_levels`: {variable} has no level {level!r} in this run "
                f"(it has {sorted(levels)})."
            )

    comparison = [*FACETS, "slice_var", "metric"]
    configured = pl.col("slice_var").replace_strict(references, default=None, return_dtype=pl.String)
    is_reference = (
        pl.when(configured.is_not_null())
        .then(pl.col("slice_level") == configured)
        .otherwise(pl.col("level_order") == pl.col("level_order").min().over(comparison))
    )
    long = long.with_columns(is_reference.alias("_is_reference"))
    reference = long.filter(pl.col("_is_reference")).select(
        *FACETS,
        "slice_var",
        "metric",
        pl.col("slice_level").alias("reference_level"),
        pl.col("value").alias("reference_value"),
        pl.col("lo").alias("reference_lo"),
        pl.col("hi").alias("reference_hi"),
        pl.col("n_pos").alias("reference_n_pos"),
    )
    standard_error = (pl.col("hi") - pl.col("lo")) / (2 * Z_95)
    reference_standard_error = (pl.col("reference_hi") - pl.col("reference_lo")) / (2 * Z_95)
    half_width = Z_95 * (standard_error**2 + reference_standard_error**2).sqrt()
    return _ordered(
        long.filter(~pl.col("_is_reference"))
        .join(reference, on=comparison, how="inner", nulls_equal=True)
        .with_columns(diff=pl.col("value") - pl.col("reference_value"))
        .with_columns(
            diff_lo=pl.col("diff") - half_width,
            diff_hi=pl.col("diff") + half_width,
        )
    ).select(
        *FACETS,
        *LEVEL_COLS,
        "reference_level",
        "metric",
        "n_pos",
        "reference_n_pos",
        "value",
        "reference_value",
        "diff",
        "diff_lo",
        "diff_hi",
    )


def interaction_table(deltas: pl.DataFrame, metric: str = RANK_METRIC) -> pl.DataFrame:
    """Where a repair strategy helps more (or less) than it does overall, largest first.

    The unrepaired arm is left out - its gain is zero everywhere by definition - and so is
    the triage baseline, which is a reference to read an arm against, not a repair strategy.
    """
    return (
        _headline_window(deltas)
        .filter(
            (pl.col("contrast") == "interaction")
            & (pl.col("metric") == metric)
            & ~((pl.col("imputation_strategy") == NA) & (pl.col("gap_strategy") == NA))
            & (pl.col("aggregation") != TRIAGE_AGG)
        )
        .drop_nulls("delta")
        .select(
            *FACETS, *LEVEL_COLS, "n_pos", "metric",
            pl.col("value").alias("gain_in_level"),
            pl.col("reference").alias("gain_overall"),
            pl.col("delta").alias("interaction"),
        )
        .sort(pl.col("interaction").abs(), descending=True)
    )
