"""Heatmap: how much each missing data handling changes the AUPRC (or AUROC) of one EWS.

A heatmap for a non-technical audience. Rows are the handling strategies, columns the
dataset x endpoint cells, each against the mean without handling at T_max. Blue = better,
red = worse.

  * AUPRC (default) - the relative change, auprc_a / auprc_b - 1. A cell whose contrast is not
    rejected after Holm (the confirmatory test) is white with "n.s.".
  * AUROC (--metric auroc) - the absolute difference (a relative change would mislead, chance
    is 0.5, not 0). AUROC is not tested: a white cell only means the paired-bootstrap 95% CI
    of the difference includes 0, unadjusted.

Reads `summary_contrasts.csv` (Stage C) of the newest run of each endpoint under each run root.

`uv run python -m ews_eval.extras.plotting.make_handling_heatmap outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu`
`uv run python -m ews_eval.extras.plotting.make_handling_heatmap outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --endpoints mortality_48h_30min icu_30min --metric auroc --ews MEWS`
"""

import argparse
from pathlib import Path

import matplotlib

# A figure is written, never shown.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend has to be set first
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from ews_eval.extras.runs import (  # noqa: E402
    ENDPOINT_KINDS,
    comparison_dir,
    endpoint_kind,
    newest_run,
    pred_util_dir,
    short_dataset_label,
)

SUMMARY_FILE = "summary_contrasts.csv"
KIND_LABELS = {
    "mortality": "Mortality",
    "sepsis": "Sepsis",
    "icu": "ICU",
}
# rows top to bottom: (group, family, level, label)
STRATEGIES = [
    ("Imputation", "imputation_vs_none", "forward", "LOCF"),
    ("Imputation", "imputation_vs_none", "linear-extrapolate", "Linear extrapolation"),
    ("Imputation", "imputation_vs_none", "running-mean", "Running mean"),
    ("Gap strategy", "gap_strategy_vs_none", "assume-row-worst", "Assume-row-worst"),
    ("Gap strategy", "gap_strategy_vs_none", "assume-worst", "Assume-worst"),
    ("Normalization", "norm_vs_raw", "mean", "Normalization"),
]
# per metric: the colour scale (clipped at color_limit; a cell beyond it keeps its printed
# value) and the labels
METRICS = {
    "auprc": {
        "color_limit": 0.6,
        "colorbar_ticks": {
            -0.6: "−60 %",
            -0.3: "−30 %",
            0: "0",
            0.3: "+30 %",
            0.6: "+60 %",
        },
        "colorbar_label": "AUPRC change vs. no handling",
        "footer": "{ews}, mean over the observation window; white = not significant (Holm)",
    },
    "auroc": {
        "color_limit": 0.04,
        "colorbar_ticks": {
            -0.04: "−0.04",
            -0.02: "−0.02",
            0: "0",
            0.02: "+0.02",
            0.04: "+0.04",
        },
        "colorbar_label": "AUROC difference vs. no handling",
        "footer": (
            "{ews}, mean over the observation window; "
            "white = 95% CI of the difference includes 0 (unadjusted)"
        ),
    },
}
NOT_SIGNIFICANT_COLOR = "#ffffff"
NOT_SIGNIFICANT_TEXT = "#8c8c8c"


def handling_cells(summary: pl.DataFrame, ews_model: str, metric: str) -> pl.DataFrame:
    """`family`, `level`, `cell_value`, `significant` of the drawn strategies of one EWS."""
    keys = pl.DataFrame(
        {
            "family": [family for _, family, _, _ in STRATEGIES],
            "level": [level for _, _, level, _ in STRATEGIES],
        }
    )
    rows = summary.filter(pl.col("ews_model") == ews_model).join(
        keys,
        on=["family", "level"],
        how="inner",
    )
    if metric == "auprc":
        cell_value = pl.col("auprc_a") / pl.col("auprc_b") - 1
        significant = pl.col("reject")
    else:
        cell_value = pl.col("auroc_diff")
        significant = (pl.col("auroc_lo") > 0) | (pl.col("auroc_hi") < 0)
    return rows.select(
        "family",
        "level",
        cell_value=cell_value,
        significant=significant,
    )


def collect(roots: list[Path], endpoints: list[str], ews_model: str, metric: str) -> pl.DataFrame:
    frames = []
    for root in roots:
        for endpoint in endpoints:
            endpoint_dir = pred_util_dir(root) / endpoint
            if not endpoint_dir.is_dir():
                continue
            run_dir = newest_run(endpoint_dir, SUMMARY_FILE)
            if run_dir is None:
                raise SystemExit(f"No run under {endpoint_dir} carries {SUMMARY_FILE}.")
            print(f"  {run_dir}")
            summary = pl.read_csv(run_dir / SUMMARY_FILE, infer_schema_length=None)
            frames.append(
                handling_cells(summary, ews_model, metric).with_columns(
                    dataset=pl.lit(short_dataset_label(run_dir)),
                    kind=pl.lit(endpoint_kind(endpoint)),
                )
            )
    if not frames:
        raise SystemExit(f"None of {endpoints} exists under {roots}.")
    return pl.concat(frames)


def cell_text(value: float, metric: str) -> str:
    text = f"{value * 100:+.0f} %" if metric == "auprc" else f"{value:+.3f}"
    return text.replace("-", "−")


def figure(table: pl.DataFrame, metric: str, ews_model: str) -> plt.Figure:
    metric_spec = METRICS[metric]
    color_limit = metric_spec["color_limit"]
    datasets = list(dict.fromkeys(table["dataset"].to_list()))
    columns = [
        (dataset, kind)
        for dataset in datasets
        for kind in ENDPOINT_KINDS
        if table.filter((pl.col("dataset") == dataset) & (pl.col("kind") == kind)).height
    ]
    cell_values = np.full((len(STRATEGIES), len(columns)), np.nan)
    significant = np.zeros((len(STRATEGIES), len(columns)), dtype=bool)
    for row_index, (_, family, level, _) in enumerate(STRATEGIES):
        for column_index, (dataset, kind) in enumerate(columns):
            cell = table.filter(
                (pl.col("dataset") == dataset)
                & (pl.col("kind") == kind)
                & (pl.col("family") == family)
                & (pl.col("level") == level)
            )
            if cell.height != 1:
                raise SystemExit(f"Expected one row for {dataset} {kind} {level}, got {cell}")
            cell_values[row_index, column_index] = cell["cell_value"][0]
            significant[row_index, column_index] = cell["significant"][0]

    fig, axes = plt.subplots(figsize=(8, 4.4))
    colormap = plt.get_cmap("RdBu").copy()
    # non-significant cells are masked and drawn in the "bad" colour
    colormap.set_bad(NOT_SIGNIFICANT_COLOR)
    image = axes.imshow(
        np.ma.masked_where(~significant, np.clip(cell_values, -color_limit, color_limit)),
        cmap=colormap,
        vmin=-color_limit,
        vmax=color_limit,
        aspect="auto",
    )
    for row_index in range(len(STRATEGIES)):
        for column_index in range(len(columns)):
            if not significant[row_index, column_index]:
                text, color = "n.s.", NOT_SIGNIFICANT_TEXT
            else:
                value = cell_values[row_index, column_index]
                text = cell_text(value, metric)
                color = "white" if abs(value) > 0.6 * color_limit else "black"
            axes.text(
                column_index,
                row_index,
                text,
                ha="center",
                va="center",
                fontsize=10,
                color=color,
            )

    # thin grid between the cells (cell edges sit at the half integers)
    axes.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    axes.set_yticks(np.arange(len(STRATEGIES) + 1) - 0.5, minor=True)
    axes.grid(which="minor", color="#d9d9d9", linewidth=0.8)
    axes.tick_params(which="minor", length=0)
    axes.set_xticks(
        range(len(columns)),
        [KIND_LABELS[kind] for _, kind in columns],
        fontsize=10,
    )
    axes.set_yticks(
        range(len(STRATEGIES)),
        [label for _, _, _, label in STRATEGIES],
        fontsize=10,
    )
    axes.tick_params(axis="both", length=0)
    axes.xaxis.tick_top()

    # dataset names above the endpoint labels, black lines between the datasets
    for dataset in datasets:
        dataset_columns = [index for index, (name, _) in enumerate(columns) if name == dataset]
        axes.annotate(
            dataset,
            xy=(np.mean(dataset_columns), 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 26),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
        if dataset_columns[0] > 0:
            axes.axvline(dataset_columns[0] - 0.5, color="black", linewidth=1.5)

    # strategy groups: a black line between them and, for groups of several rows, the group
    # name left of the row labels (a one-row group is named by its row label)
    group_names = [group for group, _, _, _ in STRATEGIES]
    for row_index in range(1, len(STRATEGIES)):
        if group_names[row_index] != group_names[row_index - 1]:
            axes.axhline(row_index - 0.5, color="black", linewidth=1.5)
    for group in dict.fromkeys(group_names):
        group_rows = [index for index, name in enumerate(group_names) if name == group]
        if len(group_rows) == 1:
            continue
        axes.annotate(
            group,
            xy=(0, np.mean(group_rows)),
            xycoords=("axes fraction", "data"),
            xytext=(-118, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            rotation=90,
            fontsize=10,
            fontweight="bold",
        )
    for spine in axes.spines.values():
        spine.set_visible(False)

    colorbar = fig.colorbar(image, ax=axes, fraction=0.03, pad=0.02, extend="both")
    colorbar.set_ticks(list(metric_spec["colorbar_ticks"]))
    colorbar.set_ticklabels(list(metric_spec["colorbar_ticks"].values()), fontsize=9)
    colorbar.set_label(metric_spec["colorbar_label"], fontsize=10)
    colorbar.outline.set_visible(False)
    fig.text(
        0.5,
        0.01,
        metric_spec["footer"].format(ews=ews_model),
        ha="center",
        fontsize=9,
        color="#595959",
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Heatmap of the missing data handling of an EWS")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, e.g. outputs/runs/nemsis_full_run",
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
        choices=list(METRICS),
        default="auprc",
        help="Relative AUPRC change (default) or absolute AUROC difference",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the files go (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()
    table = collect([Path(root) for root in args.runs], args.endpoints, args.ews, args.metric)
    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = figure(table, args.metric, args.ews)
    stem = f"handling_heatmap_{args.ews}_{args.metric}"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    csv_path = out_dir / f"{stem}.csv"
    table.write_csv(csv_path)
    print(f"Wrote {png_path}\nWrote {csv_path}")


if __name__ == "__main__":
    main()
