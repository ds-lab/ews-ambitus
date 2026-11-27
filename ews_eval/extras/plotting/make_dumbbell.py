"""Dumbbell: one EWS over the trajectory against the same EWS at the first assessment.

One row per dataset x endpoint: the triage arm (first value of each vital, scored once) and
the trajectory arm (forward fill, `--aggregation` over [t0, T_max]) of the pre-specified
contrast `aggregation_vs_triage` - the arms that were tested, not the best arm. Two figures
from the same arms:

  * dumbbell_<ews>_<aggregation>_lift.png - AUPRC lift (AUPRC / prevalence), so endpoints of
    different prevalence share an axis; a filled dot is significant after Holm (the
    confirmatory test);
  * dumbbell_<ews>_<aggregation>_auroc.png - AUROC; a filled dot means the paired-bootstrap
    95% CI of the AUROC difference excludes 0 (AUROC is secondary: interval, no test).

Reads `summary_contrasts.csv` and `summary_max_offset.csv` (Stage C) of the newest run of each
endpoint under each run root, and writes the figures and their numbers as CSV.

`uv run python -m ews_eval.extras.plotting.make_dumbbell outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icu_30min icd10_sepsis_30min mimic_mortality_48h mimic_icu mimic_icd10_sepsis`
`uv run python -m ews_eval.extras.plotting.make_dumbbell outputs/runs/mcmed_full_run --endpoints icu_30min --ews MEWS --aggregation max`
"""

import argparse
from pathlib import Path

import matplotlib

# A figure is written, never shown.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend has to be set first
import polars as pl  # noqa: E402

from ews_eval.extras.plotting.style import ENDPOINT_COLORS  # noqa: E402
from ews_eval.extras.runs import (  # noqa: E402
    comparison_dir,
    endpoint_kind,
    newest_run,
    pred_util_dir,
    short_dataset_label,
)

FAMILY = "aggregation_vs_triage"
CONTRASTS_SUMMARY = "summary_contrasts.csv"
ARMS_SUMMARY = "summary_max_offset.csv"
KIND_LABELS = {
    "mortality": "Mortality 48 h",
    "icu": "ICU admission",
    "sepsis": "Sepsis",
}
TRIAGE_COLOR = "#9a9a9a"
FONT = {"font.size": 13}
# per figure: the columns it draws and how its axis reads
FIGURES = {
    "lift": {
        "log": True,
        "ticks": [1, 2, 5, 10, 20],
        "tick_format": "{}×",
        "xlim": (1, 30),
        "value_format": "{:.1f}",
        "xlabel": "AUPRC as a multiple of the prevalence (1× = chance)",
    },
    "auroc": {
        "log": False,
        "ticks": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "tick_format": "{}",
        "xlim": (0.5, 1.0),
        "value_format": "{:.2f}",
        "xlabel": "AUROC (0.5 = chance, 1 = perfect separation)",
    },
}


def time_label(minutes: int) -> str:
    return f"{minutes // 60:g} h" if minutes >= 60 else f"{minutes} min"


def arm_auroc(arms: pl.DataFrame, ews_model: str, aggregation: str, imputation: str) -> float:
    """AUROC of one arm at T_max (unmasked, raw score, no gap strategy, no window)."""
    return (
        arms.filter(
            (pl.col("ews_model") == ews_model)
            & (pl.col("mask_id") == "none")
            & (pl.col("score_kind") == "raw")
            & (pl.col("gap_strategy") == "none")
            & (pl.col("window") == "none")
            & (pl.col("aggregation") == aggregation)
            & (pl.col("imputation_strategy") == imputation)
        )
        .select("auroc")
        .item()
    )


def endpoint_row(contrast: dict, arms: pl.DataFrame, ews_model: str, aggregation: str) -> dict:
    """The two arms of one endpoint in AUPRC lift and AUROC, with what decides a filled dot."""
    prevalence = contrast["n_pos"] / contrast["n"]
    return {
        "n": contrast["n"],
        "n_pos": contrast["n_pos"],
        "t_max": contrast["offset_min"],
        "triage_lift": contrast["auprc_b"] / prevalence,
        "trajectory_lift": contrast["auprc_a"] / prevalence,
        "lift_significant": contrast["reject"],
        "triage_auroc": arm_auroc(arms, ews_model, "triage", "none"),
        "trajectory_auroc": arm_auroc(arms, ews_model, aggregation, "forward"),
        "auroc_diff_lo": contrast["auroc_lo"],
        "auroc_diff_hi": contrast["auroc_hi"],
        # the CI of the paired AUROC difference excludes 0
        "auroc_significant": contrast["auroc_lo"] > 0 or contrast["auroc_hi"] < 0,
    }


def collect(
    roots: list[Path],
    endpoints: list[str],
    ews_model: str,
    aggregation: str,
) -> pl.DataFrame:
    rows = []
    for root in roots:
        for endpoint in endpoints:
            endpoint_dir = pred_util_dir(root) / endpoint
            if not endpoint_dir.is_dir():
                continue
            run_dir = newest_run(endpoint_dir, CONTRASTS_SUMMARY)
            if run_dir is None:
                raise SystemExit(f"No run under {endpoint_dir} carries {CONTRASTS_SUMMARY}.")
            contrasts = pl.read_csv(run_dir / CONTRASTS_SUMMARY, infer_schema_length=None).filter(
                (pl.col("family") == FAMILY)
                & (pl.col("ews_model") == ews_model)
                & (pl.col("level") == aggregation)
            )
            if contrasts.height != 1:
                raise SystemExit(
                    f"{run_dir} has no {FAMILY} contrast of {ews_model} at level {aggregation!r}."
                )
            arms = pl.read_csv(run_dir / ARMS_SUMMARY, infer_schema_length=None)
            contrast = contrasts.row(0, named=True)
            rows.append(
                {
                    "dataset": (
                        f"{short_dataset_label(run_dir)}\n{time_label(contrast['offset_min'])}"
                    ),
                    "kind": endpoint_kind(endpoint),
                    **endpoint_row(contrast, arms, ews_model, aggregation),
                    "run": str(run_dir),
                }
            )
    if not rows:
        raise SystemExit(f"None of {endpoints} exists under {roots}.")
    return pl.DataFrame(rows)


def figure(table: pl.DataFrame, metric: str, ews_model: str, aggregation: str) -> plt.Figure:
    spec = FIGURES[metric]
    triage_column, trajectory_column = f"triage_{metric}", f"trajectory_{metric}"
    significant_column = f"{metric}_significant"
    with plt.rc_context(FONT):
        fig, axis = plt.subplots(figsize=(10, 6.2))
        group_gap = 0.9  # blank space between two datasets
        position, label_positions, group_centres = 0.0, [], []
        for dataset_label in table["dataset"].unique(maintain_order=True):
            rows = table.filter(pl.col("dataset") == dataset_label)
            start = position
            for row in rows.iter_rows(named=True):
                color = ENDPOINT_COLORS[row["kind"]]
                axis.annotate(
                    "",
                    xy=(row[trajectory_column], position),
                    xytext=(row[triage_column], position),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": color,
                        "linewidth": 2,
                        "shrinkA": 6,
                        "shrinkB": 6,
                    },
                )
                axis.scatter(row[triage_column], position, s=90, color=TRIAGE_COLOR, zorder=3)
                axis.scatter(
                    row[trajectory_column],
                    position,
                    s=110,
                    zorder=3,
                    edgecolors=color,
                    linewidths=2,
                    facecolors=color if row[significant_column] else "white",
                )
                # the two values beside their dots, a fixed distance in points on either scale
                axis.annotate(
                    spec["value_format"].format(row[triage_column]),
                    (row[triage_column], position),
                    xytext=(-12, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=10,
                    color="#555555",
                )
                axis.annotate(
                    spec["value_format"].format(row[trajectory_column]),
                    (row[trajectory_column], position),
                    xytext=(12, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=10,
                    color="#222222",
                )
                label_positions.append((position, KIND_LABELS[row["kind"]]))
                position -= 1
            group_centres.append(((start + position + 1) / 2, dataset_label))
            position -= group_gap

        axis.set_yticks(
            [y_position for y_position, _ in label_positions],
            [label for _, label in label_positions],
        )
        axis.tick_params(axis="y", length=0)
        for centre, dataset_label in group_centres:
            axis.text(
                -0.22,
                centre,
                dataset_label,
                transform=axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=12,
                fontweight="bold",
            )
        if spec["log"]:
            axis.set_xscale("log")
        axis.set_xticks(
            spec["ticks"],
            [spec["tick_format"].format(tick) for tick in spec["ticks"]],
        )
        axis.minorticks_off()
        axis.set_xlim(*spec["xlim"])
        axis.set_xlabel(spec["xlabel"])
        axis.grid(axis="x", color="#e5e5e5")
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        handles = [
            plt.Line2D([], [], marker="o", color=TRIAGE_COLOR, linestyle="", markersize=9),
            plt.Line2D([], [], marker="o", color="#333333", linestyle="", markersize=9),
        ]
        axis.legend(
            handles,
            [
                f"{ews_model}, first assessment",
                f"{ews_model} over the trajectory ({aggregation})",
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            frameon=False,
        )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="One EWS over the trajectory against triage")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, top to bottom, e.g. outputs/runs/nemsis_full_run",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        required=True,
        help="Endpoints, in the order of the rows; a run root without one of them skips it",
    )
    parser.add_argument(
        "--ews",
        default="NEWS",
        help="EWS (default: NEWS)",
    )
    parser.add_argument(
        "--aggregation",
        default="mean",
        help=f"Trajectory aggregation, a level of {FAMILY} (default: mean)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the files go (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()
    table = collect([Path(root) for root in args.runs], args.endpoints, args.ews, args.aggregation)
    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"dumbbell_{args.ews}_{args.aggregation}"
    csv_path = out_dir / f"{stem}.csv"
    table.write_csv(csv_path)
    written = [csv_path]
    for metric in FIGURES:
        fig = figure(table, metric, args.ews, args.aggregation)
        png_path = out_dir / f"{stem}_{metric}.png"
        fig.savefig(png_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(png_path)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
