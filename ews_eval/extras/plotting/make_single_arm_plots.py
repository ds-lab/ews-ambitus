"""Every single arm at T_max: AUPRC or AUROC with its bootstrap 95% CI, per EWS and endpoint.

For each run root one figure per metric: one panel per EWS (rows) and endpoint (columns), the
aggregations on the y axis and the seven handling strategies side by side within each
aggregation. Each column keeps its own x axis; the dashed line is the prevalence (AUPRC) or
chance (AUROC). Values come from the newest `metrics.parquet` of each endpoint, on the fixed
cohort (`reaching_end`), unmasked and without a window - nothing is recomputed.

Writes `single_arms_<run root>_<metric>.pdf/.png` per run root and metric, and every drawn arm
of all run roots as `single_arms.csv`.

`uv run python -m ews_eval.extras.plotting.make_single_arm_plots outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu`
`uv run python -m ews_eval.extras.plotting.make_single_arm_plots outputs/runs/mcmed_full_run --endpoints icu_30min --metrics auroc`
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
    ENDPOINT_LABELS,
    FIGURE_FONT,
    FIGURE_WIDTH,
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

# embed TrueType (Type 42) fonts in the PDF: publishers often refuse matplotlib's default Type 3
plt.rcParams["pdf.fonttype"] = 42

EWS_MODELS = ["NEWS", "MEWS", "CEWS", "qSOFA"]
AGGREGATIONS = {
    "triage": "Triage",
    "latest": "Latest",
    "max": "Maximum",
    "mean": "Mean",
    "ewm": "EWM",
    "latest-triage": "Latest−triage",
    "median": "Median",
    "min": "Minimum",
    "span": "Span",
    "std": "SD",
    "meanmax": "Meanmax",
}
# the seven handling strategies, as (imputation, gap strategy, score kind) of the arm; None =
# no strategy of that family
HANDLINGS = {
    "No handling": (None, None, "raw"),
    "LOCF": ("forward", None, "raw"),
    "Running mean": ("running-mean", None, "raw"),
    "Linear extrapolation": ("linear-extrapolate", None, "raw"),
    "Assume-worst": (None, "assume-worst", "raw"),
    "Assume-row-worst": (None, "assume-row-worst", "raw"),
    "Normalization": (None, None, "norm"),
}
# Okabe-Ito, black first; the marker shape repeats the identity for greyscale and CVD readers
HANDLING_COLORS = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
HANDLING_MARKERS = ["o", "s", "D", "v", "^", "<", ">"]
FIGURE_HEIGHT = 21.5 * CENTIMETRE


def strategy_match(column: str, value: str | None) -> pl.Expr:
    return pl.col(column).is_null() if value is None else pl.col(column) == value


def single_arms(metrics: pl.DataFrame, dataset: str, endpoint: str, run_dir: str) -> pl.DataFrame:
    """The arms of the seven handlings at the run's largest offset, on the fixed cohort,
    unmasked and without a window, with their 1,000-draw bootstrap CIs."""
    metrics = metrics.filter(
        (pl.col("cohort") == "reaching_end")
        & (pl.col("mask_id") == "none")
        & (pl.col("window") == "none")
    )
    metrics = metrics.filter(pl.col("offset_min") == metrics["offset_min"].max())
    frames = []
    for handling, (imputation, gap, score_kind) in HANDLINGS.items():
        frames.append(
            metrics.filter(
                strategy_match("imputation_strategy", imputation)
                & strategy_match("gap_strategy", gap)
                & (pl.col("score_kind") == score_kind)
            ).select(
                pl.lit(dataset).alias("dataset"),
                pl.lit(endpoint).alias("endpoint"),
                "ews_model",
                pl.lit(handling).alias("handling"),
                "aggregation",
                "offset_min",
                "n",
                "n_pos",
                "prevalence",
                "auprc",
                "auprc_lo",
                "auprc_hi",
                "auroc",
                "auroc_lo",
                "auroc_hi",
                pl.lit(run_dir).alias("run_dir"),
            )
        )
    return pl.concat(frames)


def collect(roots: list[Path], endpoints: list[str]) -> pl.DataFrame:
    frames = []
    for root in roots:
        for endpoint in endpoints:
            endpoint_dir = pred_util_dir(root) / endpoint
            if not endpoint_dir.is_dir():
                continue
            run_dir = newest_run(endpoint_dir)
            if run_dir is None:
                raise SystemExit(f"No run under {endpoint_dir} carries {METRICS_FILE}.")
            print(f"  {run_dir}")
            frames.append(
                single_arms(
                    # read raw: the strategy nulls are matched as nulls
                    pl.read_parquet(run_dir / METRICS_FILE),
                    dataset=short_dataset_label(run_dir),
                    endpoint=endpoint_kind(endpoint),
                    run_dir=str(run_dir),
                ).with_columns(run_root=pl.lit(Path(root).name))
            )
    if not frames:
        raise SystemExit(f"None of {endpoints} exists under {roots}.")
    return pl.concat(frames)


def figure(arms: pl.DataFrame, metric: str) -> plt.Figure:
    """One panel per EWS (rows) and endpoint (columns) of one dataset."""
    endpoints = [kind for kind in ENDPOINT_KINDS if kind in arms["endpoint"].to_list()]
    ews_models = [ews for ews in EWS_MODELS if ews in arms["ews_model"].to_list()]
    aggregations = list(AGGREGATIONS)
    handlings = list(HANDLINGS)
    # the arms of one aggregation spread over 0.8 of its row, centred on the row
    spread = 0.8 / len(handlings)
    centre = (len(handlings) - 1) / 2
    with plt.rc_context(FIGURE_FONT):
        fig, axes = plt.subplots(
            len(ews_models),
            len(endpoints),
            figsize=(FIGURE_WIDTH, FIGURE_HEIGHT * len(ews_models) / len(EWS_MODELS)),
            sharex="col",
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        for column_index, endpoint in enumerate(endpoints):
            endpoint_rows = arms.filter(pl.col("endpoint") == endpoint)
            prevalence = endpoint_rows["prevalence"][0]
            for row_index, ews_model in enumerate(ews_models):
                axis = axes[row_index, column_index]
                panel = endpoint_rows.filter(pl.col("ews_model") == ews_model)
                for handling_index, handling in enumerate(handlings):
                    for arm in panel.filter(pl.col("handling") == handling).iter_rows(named=True):
                        if arm["aggregation"] not in AGGREGATIONS:
                            continue
                        position = (
                            aggregations.index(arm["aggregation"])
                            + (handling_index - centre) * spread
                        )
                        value = arm[metric]
                        low = arm[f"{metric}_lo"]
                        high = arm[f"{metric}_hi"]
                        has_interval = low is not None and high is not None
                        axis.errorbar(
                            value,
                            position,
                            xerr=[[value - low], [high - value]] if has_interval else None,
                            marker=HANDLING_MARKERS[handling_index],
                            markersize=2.2,
                            markeredgewidth=0.4,
                            color=HANDLING_COLORS[handling_index],
                            elinewidth=0.5,
                            capsize=0,
                            linestyle="",
                        )
                reference = prevalence if metric == "auprc" else 0.5
                axis.axvline(
                    reference,
                    color=ZERO_COLOR,
                    linewidth=0.6,
                    linestyle="--",
                    zorder=0,
                )
                # thin separators between the aggregation rows
                for separator in range(1, len(aggregations)):
                    axis.axhline(
                        separator - 0.5,
                        color=GRID_COLOR,
                        linewidth=0.4,
                        zorder=0,
                    )
                axis.set_yticks(range(len(aggregations)))
                axis.set_yticklabels(list(AGGREGATIONS.values()))
                axis.set_ylim(len(aggregations) - 0.5, -0.5)
                axis.grid(axis="x", color=GRID_COLOR, linewidth=0.4)
                axis.set_axisbelow(True)
                style_axis(axis)
                axis.tick_params(labelsize=7, length=2, width=0.6)
                if row_index == 0:
                    axis.set_title(
                        f"{ENDPOINT_LABELS[endpoint]} (prev. {100 * prevalence:.2f}%)",
                        color=INK,
                    )
                if column_index == 0:
                    axis.set_ylabel(ews_model, color=INK)
                if row_index == len(ews_models) - 1:
                    axis.set_xlabel(f"{METRIC_LABELS[metric]}, 95% CI", color=INK)
        handles = [
            plt.Line2D(
                [],
                [],
                color=HANDLING_COLORS[handling_index],
                marker=HANDLING_MARKERS[handling_index],
                markersize=3,
                linestyle="",
                label=handling,
            )
            for handling_index, handling in enumerate(handlings)
        ]
        fig.legend(
            handles=handles,
            loc="outside lower center",
            # two lines: seven entries in one line are wider than the figure
            ncol=4,
            frameon=False,
            handletextpad=0.2,
            columnspacing=1.0,
        )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Every single arm at T_max, per run root")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, one figure per metric each, e.g. outputs/runs/nemsis_full_run",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        required=True,
        help="Endpoints, one column each; a run root without one of them skips it",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(METRIC_LABELS),
        default=list(METRIC_LABELS),
        help="Metrics, one figure each (default: auprc auroc)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the files go (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()
    arms = collect([Path(root) for root in args.runs], args.endpoints)
    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "single_arms.csv"
    arms.write_csv(csv_path)
    written = [csv_path]
    for run_root in arms["run_root"].unique(maintain_order=True):
        for metric in args.metrics:
            fig = figure(arms.filter(pl.col("run_root") == run_root), metric)
            pdf_path = out_dir / f"single_arms_{run_root}_{metric}.pdf"
            # drawn at the printed size: no tight crop; dpi keeps any rasterized part sharp
            fig.savefig(pdf_path, dpi=DPI)
            fig.savefig(pdf_path.with_suffix(".png"), dpi=200)
            plt.close(fig)
            written.append(pdf_path)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
