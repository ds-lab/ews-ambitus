"""One contrast family over the observation time T: datasets side by side, one line per series.

Reads the newest `contrasts.parquet` of each endpoint under each run root and draws the
family's difference (arm a minus arm b) at every T with its paired-bootstrap 95% CI. A filled
marker is rejected after Holm within the family, an open one is not. Nothing is recomputed.

Layout: one column per run root (each with its own T axis). `--series` picks what the lines
of one panel are - the endpoints or the EWS - and the other dimension becomes the rows. Each
panel keeps its own y axis: the differences of rare and common endpoints differ tenfold. The
series of one T are dodged sideways so their error bars do not overlap.

`--scale relative` divides the difference and its CI by arm b's value on the full sample
(100 * diff / value_b): the CI of the difference on that scale, not a bootstrap CI of the
ratio. It puts endpoints of very different prevalence on one comparable axis.

`uv run python -m ews_eval.extras.plotting.make_over_time outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu --ews NEWS --series endpoint --scale relative`
`uv run python -m ews_eval.extras.plotting.make_over_time outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu --ews NEWS MEWS CEWS qSOFA --series ews`
`uv run python -m ews_eval.extras.plotting.make_over_time outputs/runs/mcmed_full_run --endpoints icu_30min --ews NEWS MEWS`
"""

import argparse
from pathlib import Path

import matplotlib

# A figure is written, never shown.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend has to be set first
import polars as pl  # noqa: E402

from ews_eval.extras.plotting.make_contrast_comparison import (  # noqa: E402
    INK,
    ZERO_COLOR,
    style_axis,
)
from ews_eval.extras.plotting.style import (  # noqa: E402
    CENTIMETRE,
    DPI,
    ENDPOINT_COLORS,
    ENDPOINT_LABELS,
    ENDPOINT_MARKERS,
    EWS_COLORS,
    EWS_MARKERS,
    FIGURE_FONT,
    FIGURE_WIDTH,
    GRID_COLOR,
    METRIC_LABELS,
)
from ews_eval.extras.runs import (  # noqa: E402
    ENDPOINT_KINDS,
    comparison_dir,
    endpoint_kind,
    newest_contrasts,
    pred_util_dir,
    short_dataset_label,
)
from ews_eval.report.contrasts import CONTRASTS_FILE  # noqa: E402

# embed TrueType (Type 42) fonts in the PDF: publishers often refuse matplotlib's default Type 3
plt.rcParams["pdf.fonttype"] = 42

DEFAULT_FAMILY = "mean_vs_triage_over_time"
# what arm b is, for the axis label of the relative scale
REFERENCE_LABELS = {"mean_vs_triage_over_time": "triage"}
# the series of one T spread over this share of the T step
DODGE_SPAN = 0.3
# one row of panels is a compact strip; with several rows the marks get smaller
ROW_HEIGHT = {
    "single": 5.3 * CENTIMETRE,
    "several": 4.67 * CENTIMETRE,
}
MARKS = {
    "single": {
        "linewidth": 1,
        "markersize": 3.5,
        "markeredgewidth": 0.8,
        "elinewidth": 0.8,
        "grid": 0.6,
    },
    "several": {
        "linewidth": 0.8,
        "markersize": 2.8,
        "markeredgewidth": 0.6,
        "elinewidth": 0.6,
        "grid": 0.4,
    },
}


def collect(
    roots: list[Path],
    endpoints: list[str],
    family: str,
    metric: str,
    ews_models: list[str],
) -> pl.DataFrame:
    """The family's rows for `metric` and `ews_models`, one per dataset x endpoint x EWS x T."""
    frames = []
    for root in roots:
        for endpoint in endpoints:
            if not (pred_util_dir(root) / endpoint).is_dir():
                continue
            run_dir = newest_contrasts(root, endpoint)
            contrasts = pl.read_parquet(run_dir / CONTRASTS_FILE).filter(
                (pl.col("family") == family)
                & (pl.col("metric") == metric)
                & pl.col("ews_model").is_in(ews_models)
            )
            if contrasts.height == 0:
                raise SystemExit(
                    f"{run_dir} has no rows of family {family!r} in {metric} for {ews_models}."
                )
            frames.append(
                contrasts.select(
                    pl.lit(short_dataset_label(run_dir)).alias("dataset"),
                    pl.lit(endpoint_kind(endpoint)).alias("endpoint"),
                    "ews_model",
                    "offset_min",
                    "n",
                    "n_pos",
                    "value_a",
                    "value_b",
                    "diff",
                    "diff_lo",
                    "diff_hi",
                    "p_holm",
                    "reject",
                    pl.lit(str(run_dir)).alias("run_dir"),
                ).sort(
                    # the EWS in the order they were asked for, so the legend follows it
                    pl.col("ews_model").replace_strict(
                        {ews_model: index for index, ews_model in enumerate(ews_models)}
                    ),
                    "offset_min",
                )
            )
    if not frames:
        raise SystemExit(f"None of {endpoints} exists under {roots}.")
    rows = pl.concat(frames)
    duplicated = rows.group_by("dataset", "endpoint").agg(pl.col("run_dir").n_unique())
    if (duplicated["run_dir"] > 1).any():
        raise SystemExit(
            "Two endpoints of one kind under one run root - pass only one per kind to --endpoints."
        )
    return rows


def on_scale(rows: pl.DataFrame, scale: str) -> pl.DataFrame:
    """`value`, `value_lo`, `value_hi`: the difference and its CI, absolute or in % of arm b."""
    factor = 100 / pl.col("value_b") if scale == "relative" else pl.lit(1.0)
    return rows.with_columns(
        value=pl.col("diff") * factor,
        value_lo=pl.col("diff_lo") * factor,
        value_hi=pl.col("diff_hi") * factor,
    )


def dodge_shares(n_series: int) -> list[float]:
    """Where each series of one T sits, as a share of the T step, centred on T."""
    if n_series == 1:
        return [0.0]
    spacing = DODGE_SPAN / (n_series - 1)
    return [(index - (n_series - 1) / 2) * spacing for index in range(n_series)]


def y_label(metric: str, scale: str, family: str) -> str:
    metric_label = METRIC_LABELS.get(metric, metric)
    if scale == "relative":
        reference = REFERENCE_LABELS.get(family, "reference")
        return f"Δ{metric_label} in % of {reference} {metric_label},\n95% CI"
    return f"Δ{metric_label}, 95% CI"


def figure(rows: pl.DataFrame, series: str, metric: str, scale: str, family: str) -> plt.Figure:
    """Columns = datasets, lines = `series` (endpoint or ews_model), rows = the other one."""
    row_dimension = "ews_model" if series == "endpoint" else "endpoint"
    datasets = list(dict.fromkeys(rows["dataset"].to_list()))
    series_values = (
        [kind for kind in ENDPOINT_KINDS if kind in rows["endpoint"].to_list()]
        if series == "endpoint"
        else list(dict.fromkeys(rows["ews_model"].to_list()))
    )
    row_values = (
        list(dict.fromkeys(rows["ews_model"].to_list()))
        if series == "endpoint"
        else [kind for kind in ENDPOINT_KINDS if kind in rows["endpoint"].to_list()]
    )
    colors = ENDPOINT_COLORS if series == "endpoint" else EWS_COLORS
    markers = ENDPOINT_MARKERS if series == "endpoint" else EWS_MARKERS
    labels = ENDPOINT_LABELS if series == "endpoint" else {}
    layout = "single" if len(row_values) == 1 else "several"
    marks = MARKS[layout]
    shares = dict(zip(series_values, dodge_shares(len(series_values))))
    scaled = on_scale(rows, scale)
    with plt.rc_context(FIGURE_FONT):
        fig, axes = plt.subplots(
            len(row_values),
            len(datasets),
            figsize=(FIGURE_WIDTH, ROW_HEIGHT[layout] * len(row_values)),
            sharex="col",
            squeeze=False,
            layout="constrained",
        )
        for column_index, dataset in enumerate(datasets):
            dataset_rows = scaled.filter(pl.col("dataset") == dataset)
            offsets = sorted(dataset_rows["offset_min"].unique().to_list())
            step = offsets[1] - offsets[0] if len(offsets) > 1 else 1
            for row_index, row_value in enumerate(row_values):
                axis = axes[row_index, column_index]
                panel_rows = dataset_rows.filter(pl.col(row_dimension) == row_value)
                for series_value in series_values:
                    line = panel_rows.filter(pl.col(series) == series_value).sort("offset_min")
                    color = colors.get(series_value, INK)
                    positions = [
                        offset + shares[series_value] * step for offset in line["offset_min"]
                    ]
                    axis.plot(
                        positions,
                        line["value"].to_list(),
                        color=color,
                        linewidth=marks["linewidth"],
                    )
                    for position, point in zip(positions, line.iter_rows(named=True)):
                        axis.errorbar(
                            position,
                            point["value"],
                            yerr=[
                                [point["value"] - point["value_lo"]],
                                [point["value_hi"] - point["value"]],
                            ],
                            marker=markers.get(series_value, "o"),
                            markersize=marks["markersize"],
                            markeredgewidth=marks["markeredgewidth"],
                            color=color,
                            markerfacecolor=color if point["reject"] else "white",
                            elinewidth=marks["elinewidth"],
                            capsize=0,
                        )
                axis.axhline(0, color=ZERO_COLOR, linewidth=0.8, zorder=0)
                axis.set_xticks([0, *offsets])
                axis.set_xlim(left=0)
                axis.grid(axis="y", color=GRID_COLOR, linewidth=marks["grid"])
                axis.set_axisbelow(True)
                style_axis(axis)
                axis.tick_params(labelsize=7, length=2, width=0.6)
                if row_index == 0:
                    if layout == "single":
                        # the dataset name inside the top of the panel, so no title row takes
                        # height from the compact strip
                        axis.text(
                            0.5,
                            1.02,
                            dataset,
                            transform=axis.transAxes,
                            ha="center",
                            va="top",
                            color=INK,
                        )
                    else:
                        axis.set_title(dataset, color=INK)
                if column_index == 0:
                    label = y_label(metric, scale, family)
                    # the row's endpoint, or its EWS when there are several rows of them
                    if row_dimension == "endpoint" or layout == "several":
                        label = f"{ENDPOINT_LABELS.get(row_value, row_value)}\n{label}"
                    axis.set_ylabel(label, color=INK)
                if row_index == len(row_values) - 1:
                    axis.set_xlabel("Observation time T (min)", color=INK, labelpad=2)
        handles = [
            plt.Line2D(
                [],
                [],
                color=colors.get(series_value, INK),
                marker=markers.get(series_value, "o"),
                markersize=marks["markersize"],
                linewidth=marks["linewidth"],
                label=labels.get(series_value, series_value),
            )
            for series_value in series_values
        ] + [
            plt.Line2D(
                [],
                [],
                color=INK,
                marker="o",
                linestyle="",
                markersize=marks["markersize"],
                label="Holm-adjusted p < 0.05",
            ),
            plt.Line2D(
                [],
                [],
                color=INK,
                marker="o",
                markerfacecolor="white",
                linestyle="",
                markersize=marks["markersize"],
                label="not significant",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=len(handles),
            frameon=False,
            borderaxespad=0,
            borderpad=0,
        )
        # little space between the panels, the x labels and the legend
        fig.get_layout_engine().set(h_pad=0.03, w_pad=0.02, hspace=0)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="One contrast family over T, across datasets")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, one column each, e.g. outputs/runs/nemsis_full_run",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        required=True,
        help="Endpoints to draw; a run root without one of them skips it (one per kind)",
    )
    parser.add_argument(
        "--ews",
        nargs="+",
        default=["NEWS"],
        help="EWS to draw (default: NEWS)",
    )
    parser.add_argument(
        "--family",
        default=DEFAULT_FAMILY,
        help=f"Contrast family whose levels are offsets (default: {DEFAULT_FAMILY})",
    )
    parser.add_argument(
        "--metric",
        default="auprc",
        help="Contrast metric (default: auprc)",
    )
    parser.add_argument(
        "--scale",
        choices=("absolute", "relative"),
        default="absolute",
        help="Difference as is, or in %% of arm b (default: absolute)",
    )
    parser.add_argument(
        "--series",
        choices=("endpoint", "ews"),
        default=None,
        help="What the lines of a panel are (default: endpoint for one EWS, else ews)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the files go (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()
    series = args.series or ("endpoint" if len(args.ews) == 1 else "ews")
    series_column = "endpoint" if series == "endpoint" else "ews_model"

    rows = collect(
        [Path(root) for root in args.runs],
        args.endpoints,
        args.family,
        args.metric,
        args.ews,
    )
    for run_dir in rows["run_dir"].unique(maintain_order=True):
        print(f"  {run_dir}")
    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.family}_{args.metric}_{args.scale}_{'-'.join(args.ews)}"
    fig = figure(rows, series_column, args.metric, args.scale, args.family)
    pdf_path = out_dir / f"{stem}.pdf"
    # drawn at the printed size: no tight crop
    fig.savefig(pdf_path, dpi=DPI)
    fig.savefig(pdf_path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    csv_path = out_dir / f"{stem}.csv"
    rows.write_csv(csv_path)
    for path in (pdf_path, pdf_path.with_suffix(".png"), csv_path):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
