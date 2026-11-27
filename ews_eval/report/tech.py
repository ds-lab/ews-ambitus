"""Stage C data layer for a Stage B-tech run: read it and shape it for the heatmap.

The clinical report plots a curve over `offset_min`; a technical-error run has no time
axis at all. What it has is a grid - (ews x mask x imputation x gap) x target x reference
x level, one number per cell - so the shaping here is about *ordering* that grid rather
than filtering a series out of it.

Pure polars, no bokeh, for the same reason `runs.py` is: the ordering and the summary
table stay testable without a rendering dependency.
"""
import json
from pathlib import Path

import polars as pl
import yaml

from ews_eval.evaluation.technical_error import (
    LEVEL_COL,
    METRIC_COLS,
    PARAM_REFERENCE,
    REF_COL,
    SPREAD_COLS,
    TARGET_COL,
)
from ews_eval.report.runs import NA

# What one heatmap is: everything here is pinned to a single value, and the two axes
# below are what varies inside it.
PIN_COLS = ["ews_model", "mask_id", REF_COL, LEVEL_COL]

# The y axis. A "arm" is one repair strategy - what was done about the hole the mask
# knocked, which is the thing the whole stage exists to compare.
ARM_COLS = ["imputation_strategy", "gap_strategy"]
ARM_COL = "arm"
BASELINE_ARM = f"{NA} / {NA}"

# The x axis, in two panels. The targets named here are the ruleset's output; everything
# else is a parameter, i.e. a sub-score. They are separated because they are not on the
# same scale - a sub-score spans 0-3, a NEWS total spans 0-20 - and one colour ramp
# stretched over both would flatten every parameter cell into the same pale step.
SCORE_TARGETS = ("total",)

# Targets this stage refuses to measure, dropped on load.
#
# `total_normalized` is earlywarn's total over the sum of `max_score` for the parameters
# that were scoreable *in that row* - a per-row denominator, and the mask moves it. Its
# error therefore decomposes into the reconstruction error and a second term driven by the
# denominator, `T_ref * (D_abl - D_ref) / (D_ref * D_abl)`, which is proportional to how
# sick the patient was rather than to how well the arm repaired anything. On this cohort
# the denominator differed between the two sides on 96% of masked rows and the second term
# was the larger of the two, and the two targets then disagree about which arm wins
# (Spearman 0.55 against `unimputed`). Against `matched` with a gap strategy the
# denominator is pinned on both sides and the target collapses to `total` over a constant,
# so it is redundant exactly where it is not confounded. Neither reading is a
# reconstruction error, so it is not a target here.
#
# Excluded by name rather than just left out of SCORE_TARGETS: `target_order` treats
# whatever is not a score as a parameter, so an older run's rows would come back as a
# column in the parameter panel, on the 0-3 ramp.
EXCLUDED_TARGETS = ("total_normalized",)

# The error metrics the page can paint. `coverage` is deliberately not among them: it is
# not an error, it is the caveat on one - the denominator behind every cell - so it gets a
# permanent grid of its own rather than a slot in the same dropdown.
TECH_METRIC_CHOICES = ("mae", "rmse", "bias")

# `bias` is signed: the question is which side of the reference an arm lands on, so it
# takes a diverging ramp centred on zero. The others are magnitudes from zero up.
DIVERGING_METRICS = ("bias",)

# What the summary table is ranked by. Lower is better, and unlike the clinical side
# there is no baseline to beat - the reference *is* zero error by construction.
RANK_METRIC = "mae"

REQUIRED_COLS = [*PIN_COLS[:2], *ARM_COLS, *METRIC_COLS]

# Same intent as `report._VALUE_ORDER`: a dropdown reads better in a deliberate order.
_LEVEL_ORDER = ("row", "trajectory")
_REFERENCE_ORDER = (PARAM_REFERENCE, "matched")


def load_tech_metrics(path: str | Path) -> pl.DataFrame:
    """Read a Stage B-tech `tech_metrics.parquet` and make its strategy columns groupable.

    Same null-filling as `report.load_metrics` - a baseline arm carries a null strategy,
    and a null silently drops out of every `group_by` and every axis label. The spread
    columns are optional: a run written before they were kept gets them as nulls rather
    than being refused, since nothing but the tooltip reads them.

    `EXCLUDED_TARGETS` are dropped here rather than at the writer, so a run written before
    they were excluded reads the same way as one written after.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"No metrics at {path} - run Stage B-tech for this config first.")

    metrics = pl.read_parquet(path).filter(~pl.col(TARGET_COL).is_in(EXCLUDED_TARGETS))
    missing = [col for col in REQUIRED_COLS if col not in metrics.columns]
    if missing:
        raise SystemExit(
            f"{path} is missing {missing} - it was written by an older Stage B-tech. "
            f"Re-run stage_b_tech.py to regenerate it."
        )

    return metrics.with_columns(
        *[pl.col(col).fill_null(NA) for col in ARM_COLS],
        *[
            pl.lit(None, dtype=pl.Float64).alias(col)
            for col in SPREAD_COLS
            if col not in metrics.columns
        ],
    ).with_columns(
        pl.concat_str(ARM_COLS, separator=" / ").alias(ARM_COL)
    )


def load_tech_run(run_dir: str | Path) -> tuple[pl.DataFrame, dict]:
    """The metrics of a tech run plus the context needed to label the report.

    The run directory is self-describing - Stage B-tech copies the config in next to the
    manifest - so nothing here has to reach back into the cache.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"{run_dir} is not a directory.")

    metrics = load_tech_metrics(run_dir / "tech_metrics.parquet")
    manifest_path = run_dir / "manifest.json"
    config_path = run_dir / "config.yaml"

    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    return metrics, {
        # the directory leaf is a bare timestamp - the run names itself in the manifest
        "run": manifest.get("run", run_dir.name),
        "config": yaml.safe_load(config_path.read_text()) if config_path.exists() else {},
        "manifest": manifest,
    }


def _sorted_by(preferred: tuple[str, ...], values: list[str]) -> list[str]:
    """Known values first in their declared order, anything else appended sorted."""
    known = [v for v in preferred if v in values]
    return known + sorted(v for v in values if v not in known)


def dimension_values(metrics: pl.DataFrame) -> dict[str, list[str]]:
    """The pin dropdown contents: which values each pinned dimension takes in this run."""
    order = {LEVEL_COL: _LEVEL_ORDER, REF_COL: _REFERENCE_ORDER}
    return {
        dim: _sorted_by(order.get(dim, ()), metrics[dim].unique().drop_nulls().to_list())
        for dim in PIN_COLS
    }


def arm_order(metrics: pl.DataFrame) -> list[str]:
    """Arms top to bottom by how many levers they pull, alphabetical inside a tier.

    The do-nothing arm first so the rest read as departures from it, then the arms that
    pull one lever, then the combinations. Reading down the axis is then reading in order
    of how much was done - and every combination sits below both of the single-lever arms
    it is made of, which is the comparison anyone looking at a combination wants: did
    stacking the two beat either on its own?

    A null strategy counts as a lever not pulled, so a frame that skipped
    `load_tech_metrics`' null-filling still tiers the same way it labels.
    """
    levers = pl.sum_horizontal([(pl.col(col) != NA).cast(pl.Int8) for col in ARM_COLS])
    return (
        metrics.select(ARM_COL, levers.alias("_levers"))
        .unique(subset=ARM_COL)
        .sort(["_levers", ARM_COL])[ARM_COL]
        .to_list()
    )


def target_order(metrics: pl.DataFrame) -> tuple[list[str], list[str]]:
    """The two x axes: the parameters that were masked, then the ruleset's own output."""
    present = metrics[TARGET_COL].unique().to_list()
    scores = [t for t in SCORE_TARGETS if t in present]
    return sorted(t for t in present if t not in scores), scores


def summary_table(metrics: pl.DataFrame) -> pl.DataFrame:
    """One row per (ews, mask, reference, arm): what the ablation cost the *score*.

    The row level and the score targets only - the slice that answers "which repair
    strategy reconstructs the number the ruleset actually emits".
    Parameter-level detail stays in the parquet and in the report.
    """
    table = metrics.filter(
        (pl.col(LEVEL_COL) == "row") & pl.col(TARGET_COL).is_in(list(SCORE_TARGETS))
    )
    if table.height == 0:
        raise SystemExit(
            f"No row-level rows for targets {list(SCORE_TARGETS)} - this run scored no "
            f"total, which Stage B-tech should have refused to write."
        )

    return table.select(
        ["ews_model", "mask_id", REF_COL, TARGET_COL, *ARM_COLS,
         "n_patients", "n_masked", "n_covered", "coverage", "bias", "mae", "rmse"]
    ).sort([TARGET_COL, RANK_METRIC], descending=[False, False], nulls_last=True)


def arm_ranking(metrics: pl.DataFrame, target: str = "total") -> pl.DataFrame:
    """Arms ranked by their mean error on one target, averaged over ews x mask.

    `summary_table` has one row per (ews, mask, reference, arm), which is the record but
    not an answer. This collapses the first two so the page-one question - which repair
    strategy is least wrong overall - has a reading that does not depend on which mask you
    happen to look at. `mae_max` rides along because a mean over masks hides the one mask
    an arm falls apart under, and that is usually the interesting mask.
    """
    table = metrics.filter(
        (pl.col(LEVEL_COL) == "row")
        & (pl.col(REF_COL) == PARAM_REFERENCE)
        & (pl.col(TARGET_COL) == target)
    )
    if table.height == 0:
        return table.select([*ARM_COLS, "coverage", "bias", RANK_METRIC])

    return (
        table.group_by(ARM_COLS)
        .agg(
            pl.len().cast(pl.Int64).alias("n_combinations"),
            pl.col("coverage").mean(),
            pl.col("bias").mean(),
            pl.col("mae").mean(),
            pl.col("mae").max().alias("mae_max"),
            pl.col("rmse").mean(),
        )
        .sort(RANK_METRIC, nulls_last=True)
    )
