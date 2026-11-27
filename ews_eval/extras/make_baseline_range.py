"""Baseline Range: how good the same EWS looks on the same patients when only the handling of
missing data changes.

Off to the side like the rest of `ews_eval.extras`: it reads the newest `metrics.parquet` Stage B wrote
under `<run root>/pred_util/<endpoint>/<timestamp>/` and writes one CSV. It never touches the
cache and never recomputes a metric.

The Baseline Range of a metric is its spread, max - min, over the handling configurations -
per (dataset, endpoint, EWS, aggregation, T), on the `reaching_end` cohort with the expanding
window. A study that does not report its handling can sit anywhere in that span. It is a point
estimate and purely descriptive: no CI, no test - the contrast families carry the inference.

Two sets of configurations, both always written:

  all          the seven configurations on the unmasked data: no handling, the three
               imputations, the normalized score, and the two gap strategies that fill a
               missing parameter with the worst possible points
  without_gap  the same without those two gap strategies, so the share of the span they
               alone account for can be read off

Complete case (mask `full`) never enters the span - it scores a different, smaller cohort. Its
value stands beside it for comparison, null where the run has no such row.

`uv run python -m ews_eval.extras.make_baseline_range outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run`
`uv run python -m ews_eval.extras.make_baseline_range outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --endpoints mortality_48h_30min`
"""

import argparse

import polars as pl

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.windowing import EXPANDING_LABEL
from ews_eval.extras.runs import (
    METRICS_FILE,
    comparison_dir,
    newest_run,
    pred_util_dir,
)
from ews_eval.report.runs import NA, REACHING_END_COHORT, load_metrics

# The aggregations of the trajectory comparisons - family 2 in `configs/eval/contrasts/30min.yaml`
# (latest-triage is the delta EWS), and meanmax from families 2b and 6.
AGGREGATIONS = ("triage", "latest", "max", "mean", "meanmax", "ewm", "latest-triage")
METRICS = ("auprc", "auprc_lift", "auroc")

# The handling configurations on the unmasked data (`mask_id == "none"`), in the order a tie
# at the minimum or maximum is resolved. Everything else Stage B writes - assume-normal, the
# crossed imputation x gap arms, norm combined with a strategy - matches none of these rows.
CONFIGS = pl.DataFrame(
    {
        "config": [
            "none",
            "forward",
            "running-mean",
            "linear-extrapolate",
            "norm",
            "assume-worst",
            "assume-row-worst",
        ],
        "score_kind": ["raw", "raw", "raw", "raw", "norm", "raw", "raw"],
        "imputation_strategy": [NA, "forward", "running-mean", "linear-extrapolate", NA, NA, NA],
        "gap_strategy": [NA, NA, NA, NA, NA, "assume-worst", "assume-row-worst"],
        "in_without_gap": [True, True, True, True, True, False, False],
    },
).with_row_index("config_order")

HANDLING_MASK = "none"
COMPLETE_CASE_MASK = "full"
NO_HANDLING = "none"
STRATEGY_COLS = ("imputation_strategy", "gap_strategy")
GROUP_KEYS = ["ews_model", "aggregation", OFFSET_COL]
CONTEXT = ["prevalence", "n_pos", "n_cohort"]
OUTPUT_FILE = "baseline_range.csv"

OUTPUT_COLS = [
    *GROUP_KEYS,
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
    *CONTEXT,
]


def check_one_row_per_config(handling: pl.DataFrame) -> None:
    """Two rows for one configuration would make `arg_min` pick one of them at random."""
    duplicated = handling.filter(pl.struct([*GROUP_KEYS, "config"]).is_duplicated())
    if duplicated.height:
        raise SystemExit(
            f"More than one metrics row per configuration:\n"
            f"{duplicated.select(*GROUP_KEYS, 'config')}"
        )


def check_context(handling: pl.DataFrame) -> None:
    """Prevalence, n_pos and n_cohort must agree across the configurations of one group.

    They do by construction - `reaching_end` fixes the patients and no configuration withholds
    an alarm - so a disagreement means the input is not what this script assumes, and taking
    one of the values would hide that.
    """
    unique_counts = handling.group_by(GROUP_KEYS).agg(
        pl.col(column).n_unique() for column in CONTEXT
    )
    for column in CONTEXT:
        differing = unique_counts.filter(pl.col(column) > 1)
        if differing.height:
            raise SystemExit(
                f"{column} differs between the handling configurations of "
                f"{differing.select(GROUP_KEYS).to_dicts()} - expected one value per group."
            )


def baseline_range(metrics: pl.DataFrame) -> pl.DataFrame:
    """The Baseline Range table of one run's metrics frame, in long format.

    One row per (ews_model, aggregation, offset, config_set, metric). A configuration whose
    metric is null (gated by `min_positives`) drops out for that metric only, and `n_configs`
    says how many are left; a group with none left yields no row.
    """
    selected = metrics.with_columns(
        pl.col(column).fill_null(NA) for column in STRATEGY_COLS
    ).filter(
        (pl.col("cohort") == REACHING_END_COHORT)
        & (pl.col("window") == EXPANDING_LABEL)
        & pl.col("aggregation").is_in(AGGREGATIONS)
    )

    # The inner join keeps exactly the rows that are one of the seven configurations and
    # labels each with its name.
    handling = selected.filter(pl.col("mask_id") == HANDLING_MASK).join(
        CONFIGS,
        on=["score_kind", *STRATEGY_COLS],
        how="inner",
    )
    check_one_row_per_config(handling)
    check_context(handling)

    # `unpivot` turns the three metric columns into (metric, value) rows, so each metric is
    # aggregated on its own. Sorting by the config order fixes which configuration
    # `arg_min` / `arg_max` name on a tie: `group_by` keeps the row order within a group.
    long = (
        handling.unpivot(
            on=list(METRICS),
            index=[*GROUP_KEYS, "config", "config_order", "in_without_gap", *CONTEXT],
            variable_name="metric",
            value_name="value",
        )
        .drop_nulls("value")
        .sort("config_order")
    )
    by_set = pl.concat(
        [
            long.with_columns(config_set=pl.lit("all")),
            long.filter(pl.col("in_without_gap")).with_columns(config_set=pl.lit("without_gap")),
        ],
    )

    spans = by_set.group_by([*GROUP_KEYS, "config_set", "metric"]).agg(
        n_configs=pl.len(),
        value_no_handling=pl.col("value").filter(pl.col("config") == NO_HANDLING).first(),
        min=pl.col("value").min(),
        # `arg_min` is the position of the minimum within this group, so `get` picks the
        # configuration on that same row.
        config_at_min=pl.col("config").get(pl.col("value").arg_min()),
        max=pl.col("value").max(),
        config_at_max=pl.col("config").get(pl.col("value").arg_max()),
        **{column: pl.col(column).first() for column in CONTEXT},
    )

    complete_case = (
        selected.filter(
            (pl.col("mask_id") == COMPLETE_CASE_MASK)
            & (pl.col("score_kind") == "raw")
            & (pl.col("imputation_strategy") == NA)
            & (pl.col("gap_strategy") == NA)
        )
        .unpivot(
            on=list(METRICS),
            index=[*GROUP_KEYS, "n_cohort", "n_pos"],
            variable_name="metric",
            value_name="complete_case_value",
        )
        .rename(
            {
                "n_cohort": "complete_case_n_cohort",
                "n_pos": "complete_case_n_pos",
            },
        )
    )

    return (
        spans.with_columns(range=pl.col("max") - pl.col("min"))
        .join(
            complete_case,
            on=[*GROUP_KEYS, "metric"],
            how="left",
        )
        .select(OUTPUT_COLS)
        .sort([*GROUP_KEYS, "config_set", "metric"])
    )


def endpoint_tables(root: str, endpoints: list[str] | None) -> list[pl.DataFrame]:
    """The Baseline Range of every endpoint under one run root, at its newest timestamp."""
    directory = pred_util_dir(root)
    # `pred_util_dir` accepts the run root or its pred_util level; the dataset is the root
    available = {path.name: path for path in directory.iterdir() if path.is_dir()}
    wanted = sorted(available) if endpoints is None else endpoints

    tables = []
    for endpoint in wanted:
        latest = newest_run(available[endpoint]) if endpoint in available else None
        if latest is None:
            print(f"  skipped: {directory}/{endpoint} has no {METRICS_FILE}")
            continue
        print(f"  {directory.parent.name:<20} {endpoint:<28} {latest}")
        table = baseline_range(load_metrics(latest / METRICS_FILE)).select(
            pl.lit(directory.parent.name).alias("dataset"),
            pl.lit(endpoint).alias("endpoint"),
            pl.all(),
        )
        tables.append(table)
    return tables


def main():
    parser = argparse.ArgumentParser(
        description="Baseline Range: the spread of a metric over the missing-data handling",
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, one per dataset (e.g. outputs/runs/nemsis_full_run)",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        default=None,
        help="Endpoint directories to read (default: every one with a metrics.parquet)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the CSV goes (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()

    tables = [table for root in args.runs for table in endpoint_tables(root, args.endpoints)]
    if not tables:
        raise SystemExit(
            f"None of the endpoints {args.endpoints or 'found'} carries a {METRICS_FILE} "
            f"under {args.runs}."
        )

    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / OUTPUT_FILE
    csv_path.write_text(pl.concat(tables).write_csv())
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
