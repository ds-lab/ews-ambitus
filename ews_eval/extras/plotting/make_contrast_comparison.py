"""Paired contrasts of several datasets side by side: one figure per contrast family.

Off to the side like the rest of `ews_eval.extras`: it reads the newest `contrasts.parquet` of one
endpoint under each run root and never recomputes. Every dataset keeps its own tests and its
own Holm correction - nothing is pooled. The figures only put the numbers next to each other,
so a reader sees at a glance whether a difference has the same sign in every dataset.

One call covers one metric and every EWS (or one, with `--ews`): one PNG per family, plus the
drawn rows as CSV.
A family at a single offset is a forest - one row per contrast under a header per EWS, one
marker per dataset, filled = rejected after Holm, open = not. A family that varies the offset
is the difference over T - one panel per EWS, one line and 95% band per dataset.

`uv run python -m ews_eval.extras.plotting.make_contrast_comparison outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run`
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.contrasts import ACROSS_EWS
from ews_eval.extras.plotting.make_comparison import DPI
from ews_eval.extras.runs import (
    ENDPOINT_LABELS,
    comparison_dir,
    dataset_label,
    label_for,
    newest_contrasts,
    update_manifest,
)
from ews_eval.report.contrasts import CONTRASTS_FILE, with_labels
from ews_eval.report.runs import METRIC_LABELS

DEFAULT_ENDPOINT = "mortality_48h_30min"

# Okabe-Ito blue and vermillion, in the order the run roots are given. Checked with the
# dataviz palette validator (lightness band, CVD and normal-vision separation, contrast).
DATASET_COLORS = ["#0072B2", "#D55E00"]
ZERO_COLOR = "#7a7a7a"
INK = "#222222"
# Datasets of one row sit this far above and below the row's line, so their whiskers never
# overlap.
DATASET_SPREAD = 0.36


def collect(
    run_dirs: list[Path],
    metric: str | None,
    ews: str | None = None,
) -> tuple[pl.DataFrame, str]:
    """Every dataset's rows for one metric: every EWS, or only `ews`, plus the across-EWS
    families, which no EWS cuts.

    `metric=None` takes the confirmatory metric of the first run. Each row carries its
    dataset's label and colour, in the order the run roots were given.
    """
    frames = []
    for order, run_dir in enumerate(run_dirs):
        contrasts = with_labels(pl.read_parquet(run_dir / CONTRASTS_FILE))
        if metric is None:
            metric = contrasts.filter(pl.col("role") == "confirmatory")["metric"][0]
        if metric not in contrasts["metric"].unique().to_list():
            raise SystemExit(
                f"{run_dir} has no contrasts for metric {metric!r} - it offers "
                f"{sorted(contrasts['metric'].unique().to_list())}."
            )
        if ews is not None and ews not in contrasts["ews_model"].unique().to_list():
            raise SystemExit(
                f"{run_dir} has no contrasts for EWS {ews!r} - it offers "
                f"{sorted(contrasts['ews_model'].unique().to_list())}."
            )
        keep = pl.col("metric") == metric
        if ews is not None:
            keep &= pl.col("ews_model").is_in([ews, ACROSS_EWS])
        frames.append(
            contrasts.filter(keep).with_columns(
                dataset=pl.lit(dataset_label(run_dir)),
                dataset_order=pl.lit(order),
                dataset_color=pl.lit(DATASET_COLORS[order % len(DATASET_COLORS)]),
                run_dir=pl.lit(str(run_dir)),
            )
        )
    return pl.concat(frames, how="diagonal"), metric


def families_over_offsets(rows: pl.DataFrame) -> list[str]:
    """The families whose levels are offsets, in the order the config lists them."""
    offsets_per_family = rows.group_by("family", maintain_order=True).agg(
        pl.col(OFFSET_COL).n_unique().alias("n_offsets")
    )
    return offsets_per_family.filter(pl.col("n_offsets") > 1)["family"].to_list()


def draw_marker(axis, x, y, color, reject, xerr=None) -> None:
    """One estimate, with its interval when `xerr` is given: filled when Holm rejected it,
    open when it did not, and a filled diamond for a secondary metric, which carries no test
    (`reject` is null)."""
    tested = reject is not None
    axis.errorbar(
        x,
        y,
        xerr=xerr,
        fmt="o" if tested else "D",
        color=color,
        markerfacecolor=color if (reject or not tested) else "white",
        markeredgecolor=color,
        markersize=6,
        elinewidth=1.5,
        capsize=0,
    )


def style_axis(axis) -> None:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(ZERO_COLOR)
    axis.tick_params(colors=INK, labelsize=9)


def legend_handles(rows: pl.DataFrame, tested: bool) -> list:
    datasets = rows.select("dataset", "dataset_color").unique(maintain_order=True)
    handles = [
        plt.Line2D(
            [],
            [],
            color=color,
            marker="o" if tested else "D",
            linestyle="",
            markersize=6,
            label=dataset,
        )
        for dataset, color in datasets.iter_rows()
    ]
    if not tested:
        handles.append(plt.Line2D([], [], linestyle="", label="95% CI only, not tested"))
    if tested:
        handles += [
            plt.Line2D(
                [],
                [],
                color=INK,
                marker="o",
                linestyle="",
                markersize=6,
                label="rejected after Holm",
            ),
            plt.Line2D(
                [],
                [],
                color=INK,
                marker="o",
                markerfacecolor="white",
                linestyle="",
                markersize=6,
                label="not rejected",
            ),
        ]
    return handles


def forest_figure(family_rows: pl.DataFrame, metric: str, title: str) -> plt.Figure:
    """One family at a single offset: one row per contrast, one marker per dataset.

    The contrasts sit under a bold header per EWS; a family that compares the rulesets runs
    once across them and needs none.
    """
    contrasts = family_rows.select("ews_model", "pair").unique(maintain_order=True)
    ews_models = contrasts["ews_model"].unique(maintain_order=True).to_list()
    with_headers = ews_models != [ACROSS_EWS]
    n_datasets = family_rows["dataset"].n_unique()

    n_rows = contrasts.height + (len(ews_models) if with_headers else 0)
    figure, axis = plt.subplots(figsize=(9, 0.9 + 0.42 * n_rows))
    tick_positions, tick_labels, header_positions = [], [], []
    row_position = 0.0
    for ews in ews_models:
        if with_headers:
            # the EWS takes a row of its own, above its contrasts, set in bold below
            tick_positions.append(row_position)
            tick_labels.append(ews)
            header_positions.append(row_position)
            row_position += 1
        for pair in contrasts.filter(pl.col("ews_model") == ews)["pair"]:
            for row in family_rows.filter(
                (pl.col("ews_model") == ews) & (pl.col("pair") == pair)
            ).iter_rows(named=True):
                # datasets fan out around the row's line: the first above, the last below
                spread = (row["dataset_order"] - (n_datasets - 1) / 2) * (
                    DATASET_SPREAD / max(n_datasets - 1, 1)
                )
                draw_marker(
                    axis,
                    row["diff"],
                    row_position + spread,
                    row["dataset_color"],
                    row["reject"],
                    xerr=[[row["diff"] - row["diff_lo"]], [row["diff_hi"] - row["diff"]]],
                )
            tick_positions.append(row_position)
            tick_labels.append(pair)
            row_position += 1

    axis.axvline(0, color=ZERO_COLOR, linewidth=1, zorder=0)
    axis.set_yticks(tick_positions, tick_labels)
    for position, tick_label in zip(tick_positions, axis.get_yticklabels()):
        if position in header_positions:
            tick_label.set_fontweight("bold")
    axis.set_ylim(row_position - 0.5, -0.5)  # the first EWS on top
    axis.grid(axis="x", color="#e6e6e6", linewidth=0.8, zorder=0)
    axis.set_axisbelow(True)
    style_axis(axis)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel(f"Difference in {label_for(METRIC_LABELS, metric)} (A − B), 95% CI", color=INK)
    axis.set_title(title, loc="left", fontsize=11, color=INK)
    tested = family_rows["reject"].is_not_null().any()
    axis.legend(
        handles=legend_handles(family_rows, tested),
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=9,
    )
    return figure


def over_time_figure(family_rows: pl.DataFrame, metric: str, title: str) -> plt.Figure:
    """One family that varies the offset: the difference over T, one panel per EWS."""
    ews_models = family_rows["ews_model"].unique(maintain_order=True).to_list()
    n_columns = min(len(ews_models), 2)
    n_panel_rows = -(-len(ews_models) // n_columns)  # ceiling division
    figure, axes = plt.subplots(
        n_panel_rows,
        n_columns,
        figsize=(6.5 * n_columns, 4.2 * n_panel_rows),
        squeeze=False,
        sharey=True,
    )
    for axis, ews in zip(axes.flat, ews_models):
        ews_rows = family_rows.filter(pl.col("ews_model") == ews).sort("dataset_order", OFFSET_COL)
        for dataset_rows in ews_rows.partition_by("dataset_order", maintain_order=True):
            color = dataset_rows["dataset_color"][0]
            offsets = dataset_rows[OFFSET_COL].to_list()
            axis.fill_between(
                offsets,
                dataset_rows["diff_lo"].to_list(),
                dataset_rows["diff_hi"].to_list(),
                color=color,
                alpha=0.15,
                linewidth=0,
            )
            axis.plot(offsets, dataset_rows["diff"].to_list(), color=color, linewidth=2)
            for row in dataset_rows.iter_rows(named=True):
                draw_marker(axis, row[OFFSET_COL], row["diff"], color, row["reject"])
            # direct label at the line's end, so the dataset is not told by colour alone
            axis.annotate(
                dataset_rows["dataset"][0],
                (offsets[-1], dataset_rows["diff"][-1]),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        axis.axhline(0, color=ZERO_COLOR, linewidth=1, zorder=0)
        axis.set_xticks(sorted(ews_rows[OFFSET_COL].unique().to_list()))
        axis.set_xlabel("Minutes since first contact (T)", color=INK)
        panel_title = ews_rows["pair"][0] if ews == ACROSS_EWS else f"{ews}: {ews_rows['pair'][0]}"
        axis.set_title(panel_title, loc="left", fontsize=10, color=INK)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
        style_axis(axis)
    for axis in axes.flat[len(ews_models) :]:
        axis.set_visible(False)  # the empty cell of an odd number of EWS
    for axis in axes[:, 0]:
        axis.set_ylabel(f"Difference in {label_for(METRIC_LABELS, metric)}, 95% CI", color=INK)
    figure.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    tested = family_rows["reject"].is_not_null().any()
    figure.tight_layout()
    # under the panels: right of them sit the direct labels at each line's end
    handles = legend_handles(family_rows, tested)
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    return figure


def save(figure: plt.Figure, out_dir: Path, stem: str, dpi: int) -> Path:
    path = out_dir / f"{stem}.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Paired contrasts of several datasets side by side: one figure per family"
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, one per dataset (e.g. outputs/runs/eso_full_run)",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"The endpoint whose contrasts are compared (default: {DEFAULT_ENDPOINT})",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help="The metric (default: the confirmatory one, which carries the tests)",
    )
    parser.add_argument(
        "--ews",
        default=None,
        help="Cut the per-EWS families to this EWS (default: every EWS); ews_vs_news stays whole",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the figures go (default: outputs/comparisons/<run roots>)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DPI,
        help=f"Resolution of the PNG (default: {DPI})",
    )
    args = parser.parse_args()

    run_dirs = [newest_contrasts(root, args.endpoint) for root in args.runs]
    rows, metric = collect(run_dirs, args.metric, args.ews)
    for run_dir in run_dirs:
        print(f"  {dataset_label(run_dir):<16} {run_dir}")

    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"contrasts_{metric}_{args.endpoint}"
    ews_stem = stem if args.ews is None else f"contrasts_{metric}_{args.ews}_{args.endpoint}"
    endpoint_label = label_for(ENDPOINT_LABELS, args.endpoint)

    written = []
    over_offsets = families_over_offsets(rows)
    for family_rows in rows.partition_by("family", maintain_order=True):
        family = family_rows["family"][0]
        draw = over_time_figure if family in over_offsets else forest_figure
        title = f"{family_rows['family_label'][0]}, {endpoint_label}"
        figure = draw(family_rows, metric, title)
        # a family across the rulesets does not change with --ews: it keeps the name of the
        # call over every EWS and is rewritten, not copied once per EWS
        family_stem = stem if family_rows["ews_model"][0] == ACROSS_EWS else ews_stem
        written.append(save(figure, out_dir, f"{family_stem}_{family}", args.dpi))

    csv_path = out_dir / f"{ews_stem}.csv"
    csv_path.write_text(
        rows.select(
            "dataset",
            "family",
            "ews_model",
            "level",
            OFFSET_COL,
            "pair",
            "metric",
            "role",
            "n",
            "n_pos",
            "value_a",
            "value_b",
            "diff",
            "diff_lo",
            "diff_hi",
            "p",
            "p_holm",
            "reject",
            "run_dir",
        ).write_csv()
    )
    written.append(csv_path)

    update_manifest(
        out_dir,
        ews_stem,
        {
            "created": datetime.now().isoformat(timespec="seconds"),
            "endpoint": args.endpoint,
            "ews": args.ews,
            "metric": metric,
            "runs": [str(run_dir) for run_dir in run_dirs],
            "files": [path.name for path in written],
        },
    )
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
