"""How far one EWS baseline moves under the protocol decisions: three nested intervals.

Per dataset x endpoint, three nested intervals of one metric, each from the lowest to the
highest arm of a set of configurations:

  * R_h       - mean aggregation at T_max, over the handling strategies;
  * R_{a,h}   - at T_max, over the aggregations x handling strategies;
  * R_{T,a,h} - the same over every evaluated observation time T > 0. T = 0 is left out:
    there every aggregation scores only slot 0, which on the 1-minute grids holds just what
    was documented in the first minute.

Handling strategies: no handling (= assume-normal), forward fill, running mean, linear
extrapolation, normalization - the `in_without_gap` rows of `make_baseline_range.CONFIGS`. The
defaults assume-worst / assume-row-worst bound the score from above and only probe missingness
effects, so they are left out; complete case scores another cohort. Aggregations: those that
rank by the level of the score and have served as an EWS baseline before - triage, latest,
max, mean, ewm. The marker is the conventional baseline: triage at T_max without handling.

Same cohort and strategies as `make_baseline_range` (reaching_end cohort, expanding window);
with `--baseline-range` R_h is checked against its CSV. Drawn at a one-column printed size,
7.5 cm, with 7 pt text. Okabe-Ito colours that also darken from the outer to the inner
interval, so the nesting reads in greyscale; the interval widths and the diamond carry it too.

Writes the figure in `--metric` (default AUROC, comparable across endpoints) and the three
intervals of every metric in `--table-metrics` as `baseline_range_nested_<metric>.csv`.

`uv run python -m ews_eval.extras.plotting.make_baseline_range_nested outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu`
"""

import argparse
from pathlib import Path

import matplotlib

# A figure is written, never shown.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend has to be set first
import polars as pl  # noqa: E402

from ews_eval.evaluation.windowing import EXPANDING_LABEL  # noqa: E402
from ews_eval.extras.make_baseline_range import (  # noqa: E402
    CONFIGS,
    HANDLING_MASK,
    STRATEGY_COLS,
)
from ews_eval.extras.plotting.make_contrast_comparison import INK, ZERO_COLOR  # noqa: E402
from ews_eval.extras.plotting.style import (  # noqa: E402
    CENTIMETRE,
    DPI,
    GRID_COLOR,
    METRIC_LABELS,
)
from ews_eval.extras.runs import (  # noqa: E402
    ENDPOINT_KINDS,
    METRICS_FILE,
    comparison_dir,
    endpoint_kind,
    newest_run,
    pred_util_dir,
    short_dataset_label,
)
from ews_eval.report.runs import NA, REACHING_END_COHORT, load_metrics  # noqa: E402

# embed TrueType (Type 42) fonts in the PDF: publishers often refuse matplotlib's default Type 3
plt.rcParams["pdf.fonttype"] = 42

AGGREGATIONS = ["triage", "latest", "max", "mean", "ewm"]
RANGE_AGGREGATION = "mean"  # the fixed aggregation of R_h
HANDLING = CONFIGS.filter(pl.col("in_without_gap"))
ENDPOINT_TICK_LABELS = {
    "mortality": "Mort.",
    "sepsis": "Sepsis",
    "icu": "ICU",
}
# the three nested intervals, outermost first: column prefix, legend label, line width in pt,
# colour (Okabe-Ito sky blue, blue, black: darker the narrower the set)
INTERVALS = [
    ("tah", r"$R_{T,a,h}$ (all $T > 0$)", 2, "#56B4E9"),
    ("ah", r"$R_{a,h}$ ($T_{\max}$)", 4.5, "#0072B2"),
    ("h", r"$R_h$ (mean, $T_{\max}$)", 7, "#000000"),
]
MARKER_COLOR = "#D55E00"  # Okabe-Ito vermillion
FIGURE_WIDTH = 7.5 * CENTIMETRE  # one column
FIGURE_HEIGHT = 6.5 * CENTIMETRE
FONT = {
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
}


def arms(metrics: pl.DataFrame, metric: str, ews_model: str) -> pl.DataFrame:
    """`metric` of every arm of `ews_model` in the drawn configurations, one row per a x h x T."""
    selected = metrics.with_columns(pl.col(column).fill_null(NA) for column in STRATEGY_COLS)
    selected = selected.filter(
        (pl.col("cohort") == REACHING_END_COHORT)
        & (pl.col("window") == EXPANDING_LABEL)
        & (pl.col("mask_id") == HANDLING_MASK)
        & (pl.col("ews_model") == ews_model)
        & pl.col("aggregation").is_in(AGGREGATIONS)
    )
    # the inner join keeps exactly the rows that are one of the drawn handling strategies;
    # triage has no imputed variant, so it contributes no handling and normalization only
    return selected.join(
        HANDLING,
        on=["score_kind", *STRATEGY_COLS],
        how="inner",
    ).select(
        "offset_min",
        "aggregation",
        "config",
        pl.col(metric).alias("value"),
    )


def interval(frame: pl.DataFrame, prefix: str) -> dict:
    """Lowest and highest arm of a set, with the arm (aggregation / handling @ T) at each end."""
    ordered = frame.sort("value")
    lowest, highest = ordered.row(0, named=True), ordered.row(-1, named=True)
    return {
        f"{prefix}_min": lowest["value"],
        f"{prefix}_max": highest["value"],
        f"{prefix}_range": highest["value"] - lowest["value"],
        f"{prefix}_arm_at_min": (
            f"{lowest['aggregation']}/{lowest['config']}@{lowest['offset_min']}"
        ),
        f"{prefix}_arm_at_max": (
            f"{highest['aggregation']}/{highest['config']}@{highest['offset_min']}"
        ),
        f"{prefix}_n_arms": frame.height,
    }


def load(roots: list[Path], endpoints: list[str], metric: str, ews_model: str) -> pl.DataFrame:
    """One row per dataset x endpoint: the three intervals of `metric` and the conventional
    baseline. Datasets in the order of `roots`, endpoints by kind."""
    rows = []
    for root in roots:
        present = [endpoint for endpoint in endpoints if (pred_util_dir(root) / endpoint).is_dir()]
        present.sort(key=lambda endpoint: ENDPOINT_KINDS.index(endpoint_kind(endpoint)))
        for endpoint in present:
            run_dir = newest_run(pred_util_dir(root) / endpoint)
            if run_dir is None:
                raise SystemExit(f"No run of {endpoint} under {root} carries {METRICS_FILE}.")
            endpoint_arms = arms(load_metrics(run_dir / METRICS_FILE), metric, ews_model)
            t_max = endpoint_arms["offset_min"].max()
            at_t_max = endpoint_arms.filter(pl.col("offset_min") == t_max)
            conventional = at_t_max.filter(
                (pl.col("aggregation") == "triage") & (pl.col("config") == "none")
            )["value"].item()
            rows.append(
                {
                    "dataset": Path(root).name,
                    "dataset_label": short_dataset_label(run_dir),
                    "endpoint": endpoint,
                    "endpoint_kind": endpoint_kind(endpoint),
                    "t_max": t_max,
                    "triage_t_max": conventional,
                    **interval(
                        at_t_max.filter(pl.col("aggregation") == RANGE_AGGREGATION),
                        "h",
                    ),
                    **interval(at_t_max, "ah"),
                    **interval(endpoint_arms.filter(pl.col("offset_min") > 0), "tah"),
                    "run_dir": str(run_dir),
                }
            )
    if not rows:
        raise SystemExit(f"None of {endpoints} exists under {roots}.")
    return pl.DataFrame(rows)


def check_against_range_csv(
    rows: pl.DataFrame,
    range_csv: Path,
    metric: str,
    ews_model: str,
) -> None:
    """R_h must equal the without_gap range of the mean at T_max in `make_baseline_range`'s CSV."""
    reference = pl.read_csv(range_csv, infer_schema_length=None).filter(
        (pl.col("ews_model") == ews_model)
        & (pl.col("aggregation") == RANGE_AGGREGATION)
        & (pl.col("metric") == metric)
        & (pl.col("config_set") == "without_gap")
    )
    joined = rows.join(
        reference.select(
            "dataset",
            "endpoint",
            pl.col("offset_min").alias("t_max"),
            pl.col("range").alias("reference_range"),
        ),
        on=["dataset", "endpoint", "t_max"],
        how="left",
    )
    mismatch = joined.filter(
        pl.col("reference_range").is_null()
        | ((pl.col("h_range") - pl.col("reference_range")).abs() > 1e-12)
    )
    if mismatch.height:
        raise SystemExit(f"R_h differs from {range_csv}:\n{mismatch}")


def plot(rows: pl.DataFrame, metric: str) -> plt.Figure:
    # one row per dataset x endpoint, top to bottom, with a gap between the datasets
    positions, labels, group_centres = [], [], []
    position = 0.0
    for dataset_label in rows["dataset_label"].unique(maintain_order=True):
        group = []
        for kind in rows.filter(pl.col("dataset_label") == dataset_label)["endpoint_kind"]:
            positions.append(position)
            labels.append(ENDPOINT_TICK_LABELS[kind])
            group.append(position)
            position += 1
        group_centres.append((dataset_label, sum(group) / len(group)))
        position += 0.4
    with plt.rc_context(FONT):
        # constrained layout fits axes, labels and legend into the fixed size with thin
        # margins (the dataset labels are axes annotations, so they count too)
        fig, axis = plt.subplots(
            figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
            layout="constrained",
        )
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
        for row, y_position in zip(rows.iter_rows(named=True), positions):
            for prefix, _, line_width, color in INTERVALS:
                axis.plot(
                    [row[f"{prefix}_min"], row[f"{prefix}_max"]],
                    [y_position, y_position],
                    color=color,
                    linewidth=line_width,
                    solid_capstyle="butt",
                )
            axis.plot(
                row["triage_t_max"],
                y_position,
                marker="D",
                markersize=4.5,
                color=MARKER_COLOR,
                markeredgecolor="white",
                markeredgewidth=0.6,
                linestyle="",
            )
        axis.set_yticks(positions)
        axis.set_yticklabels(labels)
        axis.invert_yaxis()  # first dataset on top
        for dataset_label, centre in group_centres:
            axis.annotate(
                dataset_label,
                xy=(0, centre),
                xycoords=("axes fraction", "data"),
                # vertical, left of the endpoint tick labels
                xytext=(-34, 0),
                textcoords="offset points",
                ha="center",
                va="center",
                rotation=90,
                color=INK,
            )
        axis.set_xlabel(METRIC_LABELS.get(metric, metric), color=INK)
        axis.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(ZERO_COLOR)
        axis.tick_params(colors=INK, length=2, width=0.6)
        axis.tick_params(axis="y", length=0)
        handles = [
            plt.Line2D(
                [],
                [],
                color=color,
                linewidth=line_width,
                solid_capstyle="butt",
                label=label,
            )
            for _, label, line_width, color in INTERVALS
        ] + [
            plt.Line2D(
                [],
                [],
                marker="D",
                markersize=4.5,
                color=MARKER_COLOR,
                markeredgecolor="white",
                markeredgewidth=0.6,
                linestyle="",
                label=r"triage ($T_{\max}$)",
            )
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=2,
            frameon=False,
            handlelength=1.6,
            columnspacing=1.0,
        )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested baseline ranges of one EWS")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, top to bottom, e.g. outputs/runs/nemsis_full_run",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        required=True,
        help="Endpoints; a run root without one of them skips it",
    )
    parser.add_argument(
        "--ews",
        default="NEWS",
        help="EWS (default: NEWS)",
    )
    parser.add_argument(
        "--metric",
        default="auroc",
        help="Metric of the figure (default: auroc)",
    )
    parser.add_argument(
        "--table-metrics",
        nargs="+",
        default=["auroc", "auprc"],
        help="Metrics written as CSV (default: auroc auprc)",
    )
    parser.add_argument(
        "--baseline-range",
        default=None,
        help="baseline_range.csv of make_baseline_range: check R_h against it",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the files go (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()
    roots = [Path(root) for root in args.runs]
    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load(roots, args.endpoints, args.metric, args.ews)
    if args.baseline_range is not None:
        check_against_range_csv(rows, Path(args.baseline_range), args.metric, args.ews)
    for run_dir in rows["run_dir"].to_list():
        print(f"  {run_dir}")
    fig = plot(rows, args.metric)
    stem = f"baseline_range_nested_{args.ews}_{args.metric}"
    png_path = out_dir / f"{stem}.png"
    # no tight crop: the figure keeps its printed size
    fig.savefig(png_path, dpi=DPI)
    fig.savefig(png_path.with_suffix(".pdf"))
    plt.close(fig)
    written = [png_path, png_path.with_suffix(".pdf")]
    for metric in args.table_metrics:
        table = rows if metric == args.metric else load(roots, args.endpoints, metric, args.ews)
        csv_path = out_dir / f"baseline_range_nested_{args.ews}_{metric}.csv"
        table.drop("run_dir").write_csv(csv_path)
        written.append(csv_path)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
