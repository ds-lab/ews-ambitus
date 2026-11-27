"""Cross-run comparison: the same EWS, the same endpoint, several datasets, side by side.

Not a stage - like the rest of `ews_eval.extras`, this sits off to the side of the pipeline. It
reads what Stage B already wrote, from several run roots at once, and writes a figure plus
the numbers behind it. It never touches the cache and never recomputes a metric.

One number per bar comes from exactly this slice: the last offset with the expanding window
(`max_offset_table`, the same "whole trajectory" cut Stage C's summary table uses), one
pinned (ews x mask x score_kind x aggregation) combination, and - because Stage B writes the
full imputation x gap cross - only the single-strategy arms of it: `gap_strategy == "none"`
for the imputation comparison, `imputation_strategy == "none"` for the gap comparison. The
nine mixed combinations answer "what does this pair cost me", a different question, and are
dropped before the frame is drawn or written.

Two modes:

  strategies  A (repair family x dataset) grid - two repair families (imputation, gaps) as
              rows, one column per dataset. The family not being varied is pinned to `none`
              in each row, so a bar answers "what does this one strategy cost me". Both rows
              also carry `none (norm)`: no repair at all, the normalized score instead - the
              alternative to repairing, read against every strategy of either family.
  datasets    The datasets against each other on untouched data (imputation=none, gap=none,
              raw score), one panel per metric.

`uv run python -m ews_eval.extras.plotting.make_comparison outputs/runs/mcmed_full_run outputs/runs/nemsis_full_run`
`uv run python -m ews_eval.extras.plotting.make_comparison outputs/runs/mcmed_full_run outputs/runs/nemsis_full_run --mode datasets`
`uv run python -m ews_eval.extras.plotting.make_comparison outputs/runs/nemsis_full_run --metric auprc --ews CEWS`
"""
import argparse
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

# A figure is written, never shown - this runs in a headless container, and importing
# pyplot under the default backend there costs a warning (and sometimes a crash) per run.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend has to be set first
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from ews_eval.contract import OFFSET_COL  # noqa: E402
from ews_eval.evaluation.windowing import EXPANDING_LABEL  # noqa: E402
from ews_eval.extras.runs import (  # noqa: E402
    DEFAULT_COMPARISONS_DIR,
    ENDPOINT_LABELS,
    METRICS_FILE,
    PRED_UTIL,
    comparison_dir,
    dataset_label_for,
    label_for,
    newest_run,
    pred_util_dir,
    update_manifest,
)
from ews_eval.report.runs import (  # noqa: E402
    DIM_LABELS,
    REACHING_END_COHORT,
    METRIC_CHOICES,
    METRIC_LABELS,
    NA,
    load_run,
    no_skill_levels,
)
from ews_eval.stage_a_compute import DEFAULT_RUNS_DIR  # noqa: E402


# The third way to live with missingness, beside repairing it: leave the gaps and rescale
# the sum by the sub-scores actually available (`score_kind == "norm"`). It takes no
# strategy of either family, so its row is (none, none, norm) - relabelled to this value in
# both strategy columns, which lands it as one more bar in each row of the grid.
NORM_KIND = "norm"
NORM_BASELINE = "none (norm)"

# The two repair families, and their values in the order a reader walks them: the baseline
# first, so `none` always lands on the muted first colour and every later bar is read as a
# departure from it. `none (norm)` sits right beside it - the two unrepaired bars are the
# pair a reader compares first.
STRATEGY_DIMS = ("imputation_strategy", "gap_strategy")
STRATEGY_ORDER = {
    "imputation_strategy": (NA, NORM_BASELINE, "forward", "running-mean", "linear-extrapolate",
                            "linear", "mean"),
    "gap_strategy": (NA, NORM_BASELINE, "assume-normal", "assume-worst", "assume-row-worst"),
}

DATASET_METRICS = ("auprc_lift", "pt_max_lift")
LIFT_LABEL = "Lift multiplier"

# One hue family per repair family, keyed like STRATEGY_ORDER: a panel's hue says which
# question it answers, so the two rows of the grid are told apart before a label is read.
# Within a family the ramp runs light -> dark in the order above, which puts the `none`
# baseline on the muted end and reads as "how far from untouched data is this". A ramp that
# separates its steps by lightness stays legible under every kind of colour blindness.
STRATEGY_COLORS = {
    "imputation_strategy": ["#b9c3cf", "#768fae", "#1a4d8f", "#0a2a54"],
    "gap_strategy": ["#fdd0a2", "#f0a35e", "#d95f02", "#8a3c02"],
}

# `none (norm)` belongs to neither family, so it takes neither hue: the same neutral bar in
# both rows, hatched so it never reads as one more step of the ramp beside it.
NORM_COLOR = "#d9d9d9"
NORM_HATCH = "///"

# Datasets are identities rather than an order, so they take two hues, not one ramp.
DATASET_COLORS = ["#1a4d8f", "#d95f02"]

# The bars of one tick fill 0.8 of the unit tick spacing, leaving the group gap, but never
# grow past 0.2 each. The width is fixed per figure from its fullest panel, so a panel with
# fewer bars keeps the same width rather than fattening up, and a bar means the same
# fraction of a tick everywhere in the grid.
GROUP_SPAN = 0.8
MAX_BAR_WIDTH = 0.2
FIGSIZE = {"strategies": (16, 10), "datasets": (16, 6)}
DPI = 300

# Which CLI flag a pinned dimension is read from, for an error message the reader can act on.
FLAG_FOR_DIM = {
    "ews_model": "--ews", "mask_id": "--mask",
    "score_kind": "--score-kind", "aggregation": "--aggregation",
}


@dataclass(frozen=True)
class Endpoint:
    """One endpoint of one run root: its newest metrics, already cut to the max offset."""
    stem: str
    label: str
    path: Path
    table: pl.DataFrame
    eval_cfg: dict

    @property
    def offset(self) -> int:
        return self.table[OFFSET_COL][0]


@dataclass(frozen=True)
class RunSet:
    """One run root: which dataset it evaluated, and every endpoint it has metrics for."""
    root: Path
    key: str
    label: str
    endpoints: tuple[Endpoint, ...]


def ordered(values: list[str], preferred: tuple[str, ...]) -> list[str]:
    """Known values first in their declared order, anything else appended sorted.

    Computed once over the union across every run, never per panel - a bar's colour and
    x-position have to mean the same thing in every panel of the grid, which they only do
    if the slot list is global rather than rebuilt from whatever one panel happens to hold.
    """
    known = [v for v in preferred if v in values]
    return known + sorted(v for v in values if v not in known)


def offset_table(metrics: pl.DataFrame, offset: int | None, cohort: str) -> pl.DataFrame:
    """One offset's expanding-window rows for one cohort - `max_offset_table`, parameterised.

    `offset=None` means the largest the run has, which is what `max_offset_table` hardcodes.
    The expanding window is not optional: it is what makes a row "everything up to t" rather
    than "the last 15 minutes", the only reading that survives being compared across offsets.

    On the cohort, from `metrics.cohorts`: `reaching_end` is only the missions still present at the
    largest offset, so every offset holds the same patients and a difference between two
    offsets is information about the score alone. `reaching_t` is everyone present at that
    offset - the deployment-realistic population, but its prevalence drifts with the offset,
    and prevalence is the denominator of every lift. At the largest offset the two are
    identical by construction, which is why `max_offset_table` never had to choose.
    """
    target = metrics[OFFSET_COL].max() if offset is None else offset
    table = metrics.filter(
        (pl.col(OFFSET_COL) == target)
        & (pl.col("window") == EXPANDING_LABEL)
        & (pl.col("cohort") == cohort)
    )
    if table.height == 0:
        offsets = sorted(metrics[OFFSET_COL].unique().to_list())
        cohort_values = sorted(metrics["cohort"].unique().to_list())
        raise SystemExit(
            f"No rows at offset {target} with window '{EXPANDING_LABEL}' and cohort "
            f"{cohort!r} - this run offers offsets {offsets} and cohorts {cohort_values}. "
            f"Pick another --offset or --cohort."
        )
    return table


def load_run_set(
    root: str | Path, seen_labels: set[str], offset: int | None, cohort: str,
    only: list[str] | None = None,
) -> RunSet:
    """Every endpoint of one run root at its newest timestamp, cut to one offset's slice.

    `only` (--endpoints) skips the others before they are read, so an unrelated endpoint
    from an older run cannot stop the comparison.
    """
    root = Path(root)
    directory = pred_util_dir(root)

    endpoints = []
    dataset_cfg = {}  # every endpoint of one root shares it - the first one seen wins
    for endpoint_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        if only is not None and endpoint_dir.name not in only:
            continue
        latest = newest_run(endpoint_dir)
        if latest is None:
            print(f"  skipped: {endpoint_dir.name} has no {METRICS_FILE} under any timestamp")
            continue

        metrics, context = load_run(latest)
        try:
            table = offset_table(metrics, offset, cohort)
        except SystemExit as missing:
            raise SystemExit(f"{latest}: {missing}") from missing

        eval_cfg = (context.get("eval_config") or {}).get("evaluation") or {}
        if not dataset_cfg:
            # `load_run` already parsed config.yaml for us - no need to read it again.
            dataset_cfg = context.get("config") or {}
        endpoints.append(Endpoint(
            stem=endpoint_dir.name, label=label_for(ENDPOINT_LABELS, endpoint_dir.name),
            path=latest, table=table, eval_cfg=eval_cfg,
        ))

    if not endpoints:
        raise SystemExit(
            f"No endpoint under {directory} carries a {METRICS_FILE} - run "
            f"stage_b_evaluate.py for this config first."
        )

    key = dataset_cfg.get("dataset", {}).get("name") or root.stem
    if "name" not in dataset_cfg.get("dataset", {}):
        print(f"  note: {endpoints[0].path}/config.yaml names no dataset - using {key!r}")

    # ca_mode is per endpoint; a label per root can only carry it when the endpoints agree
    ca_modes = sorted(
        {(endpoint.eval_cfg.get("label") or {}).get("ca_mode", "all") for endpoint in endpoints}
    )
    if len(ca_modes) > 1:
        print(f"  note: the endpoints under {directory} differ in ca_mode ({ca_modes}) - "
              f"dataset label without it")
    label = dataset_label_for(key, ca_modes[0] if len(ca_modes) == 1 else "all")
    # Two roots of the same dataset (e.g. a full run and a masking-only run) would otherwise
    # draw two identically-labelled bars that a pivot silently aggregates - disambiguate.
    if label in seen_labels:
        label = f"{label} ({root.stem})"
    seen_labels.add(label)

    return RunSet(root=root, key=key, label=label, endpoints=tuple(endpoints))


def check_selection(run_sets: list[RunSet], metrics: tuple[str, ...], pins: dict[str, str]) -> None:
    """Refuse a pin or a metric a run cannot honour, naming what that run does offer.

    Runs before any row is selected, so the failure points at the file and the flag rather
    than at an empty plot.
    """
    for run in run_sets:
        for endpoint in run.endpoints:
            for metric in metrics:
                if metric not in endpoint.table.columns:
                    raise SystemExit(
                        f"{endpoint.path} carries no `{metric}` column - it was written by "
                        f"an older Stage B. Re-run stage_b_evaluate.py for {run.label}, or "
                        f"pick another --metric."
                    )
            for dim, value in pins.items():
                available = endpoint.table[dim].unique().to_list()
                if value not in available:
                    flag = FLAG_FOR_DIM.get(dim, f"--{dim}")
                    raise SystemExit(
                        f"{endpoint.path} has no rows with {dim}={value!r} - it offers "
                        f"{sorted(available)}. Pick another {flag}, or drop {run.label}."
                    )


def select_rows(table: pl.DataFrame, pins: dict[str, str]) -> pl.DataFrame:
    """The rows a set of pinned dimensions leaves.

    Without the report's `full`-mask exemption (`report.runs.EXEMPT_FROM_PIN`): it exists
    so a full-vs-none comparison survives a strategy pin, but this script pins the mask
    itself - the exemption here could only re-admit rows from a mask arm nobody asked for.
    """
    return table.filter(pl.all_horizontal(pl.col(dim) == value for dim, value in pins.items()))


def collect(
    run_sets: list[RunSet], pins: dict[str, str], metrics: tuple[str, ...], norm_baseline: bool,
) -> pl.DataFrame:
    """Every selected row of every run, long: one record per (dataset, endpoint, arm, metric).

    Stage B writes the full imputation x gap cross; only the single-strategy arms are kept -
    `gap_strategy == none` or `imputation_strategy == none` - sharing the (none, none) row as
    the common baseline. The nine mixed combinations are dropped here, once, rather than
    carried into the frame and filtered per panel.

    With `norm_baseline`, the (none, none) row of the normalized score joins them, both
    strategy columns relabelled to NORM_BASELINE so each family's panel picks it up as one
    more bar; its `score_kind` column still says `norm`, so the CSV stays honest about it.
    A run written with `normalize: false` has no such row - its bar is simply left empty.
    """
    context_cols = ["n_cohort", "n", "coverage", "n_pos", "prevalence"]
    frames = []
    for run in run_sets:
        for endpoint in run.endpoints:
            selected = select_rows(endpoint.table, pins)
            single_arm = selected.filter(
                (pl.col("gap_strategy") == NA) | (pl.col("imputation_strategy") == NA)
            )
            if norm_baseline:
                norm = (
                    select_rows(endpoint.table, {**pins, "score_kind": NORM_KIND})
                    .filter((pl.col("imputation_strategy") == NA) & (pl.col("gap_strategy") == NA))
                    .with_columns(pl.lit(NORM_BASELINE).alias(dim) for dim in STRATEGY_DIMS)
                )
                if norm.height == 0:
                    print(f"  note: {endpoint.path} has no {NORM_KIND} score (normalize: false?) "
                          f"- its '{NORM_BASELINE}' bar stays empty")
                single_arm = pl.concat([single_arm, norm])
            frame = (
                single_arm
                .select(OFFSET_COL, *STRATEGY_DIMS, "score_kind", *context_cols, *metrics)
                .unpivot(
                    index=[OFFSET_COL, *STRATEGY_DIMS, "score_kind", *context_cols],
                    on=list(metrics), variable_name="metric", value_name="value",
                )
                .with_columns(
                    dataset=pl.lit(run.key), dataset_label=pl.lit(run.label),
                    endpoint=pl.lit(endpoint.stem), endpoint_label=pl.lit(endpoint.label),
                    run=pl.lit(str(endpoint.path)),
                )
            )
            frames.append(frame)
    return pl.concat(frames)


def check_metrics(shown: pl.DataFrame, metrics: tuple[str, ...]) -> None:
    """Refuse a metric that is null across a whole dataset's selected rows.

    A missing column is a file problem `check_selection` already caught; this is a slice
    problem - the metric exists, but every value Stage B computed for it here is null (the
    realistic case: `pt_max_lift` where no cutoff beats treat-none). A missing bar is not a
    comparison, so this is the "not in common across the runs given" error.
    """
    for metric in metrics:
        for label in shown["dataset_label"].unique().to_list():
            rows = shown.filter((pl.col("metric") == metric) & (pl.col("dataset_label") == label))
            if rows.height and rows["value"].null_count() == rows.height:
                run_path = rows["run"][0]
                raise SystemExit(
                    f"`{metric}` is null for every selected row of {label} ({run_path}) - "
                    f"it is not in common across the runs given, so there is nothing to "
                    f"compare. Drop that run or pick another --metric."
                )


def bar_colors(n: int, base: list[str]) -> list[str]:
    """The house palette, extended from tab20 where a comparison outgrows it."""
    if n <= len(base):
        return base[:n]
    overflow = plt.get_cmap("tab20").colors
    return base + [matplotlib.colors.to_hex(c) for c in overflow[: n - len(base)]]


def family_colors(groups: list[str], dim: str) -> list[str]:
    """One colour per bar of a family's panel: the family's ramp, `none (norm)` set aside.

    The ramp is dealt out over the family's own values only, so `none (norm)` neither takes
    a step of it nor pushes the last strategy off the end into the tab20 overflow.
    """
    ramp = iter(bar_colors(sum(g != NORM_BASELINE for g in groups), STRATEGY_COLORS[dim]))
    return [NORM_COLOR if g == NORM_BASELINE else next(ramp) for g in groups]


def family_rows(dim: str) -> pl.Expr:
    """The rows one family's panel draws: the other family pinned to an unrepaired baseline.

    Shared by the bar groups and the panels' bars, so the two cannot drift apart.
    """
    other = STRATEGY_DIMS[1 - STRATEGY_DIMS.index(dim)]
    return pl.col(other).is_in([NA, NORM_BASELINE])


def bar_width(n_groups: int) -> float:
    """One bar's width when `n_groups` bars share a tick - see GROUP_SPAN."""
    return min(MAX_BAR_WIDTH, GROUP_SPAN / max(n_groups, 1))


def grouped_bars(
    ax, panel: pl.DataFrame, group_col: str, groups: list[str], categories: list[str],
    colors: list[str], width: float,
) -> None:
    """One panel: `categories` on x, one bar per `groups` entry, offset around each tick.

    A (category, group) combination this run never produced is looked up as NaN, which `bar`
    draws as a gap rather than a shifted bar - this is the one mechanism that handles every
    "missing" case (an endpoint absent from a dataset, a strategy absent from a run).
    """
    lookup = {
        (row["endpoint_label"], row[group_col]): row["value"]
        for row in panel.iter_rows(named=True)
    }
    x = np.arange(len(categories))
    offsets = (np.arange(len(groups)) - (len(groups) - 1) / 2) * width
    for offset, group, color in zip(offsets, groups, colors):
        values = np.array([lookup.get((c, group), np.nan) for c in categories], dtype=float)
        hatch = NORM_HATCH if group == NORM_BASELINE else None
        bars = ax.bar(x + offset, values, width, label=group, color=color, hatch=hatch,
                      edgecolor="#555555" if hatch else None, linewidth=0)
        # Empty string rather than the formatted number on a NaN gap - bar_label would
        # otherwise print the literal text "nan" over a bar that was never drawn.
        labels = ["" if np.isnan(v) else f"{v:.2f}" for v in values]
        ax.bar_label(bars, labels=labels, fontsize=7, padding=2)


def style_panel(
    ax, title: str, ylabel: str, categories: list[str], no_skill: float | None,
    legend: bool,
) -> None:
    """The house look: no box, category ticks, and the no-skill reference where one exists."""
    # wrapped, so "48h Mortality (no CA)" and its neighbours do not run into each other
    ax.set_xticks(np.arange(len(categories)), [textwrap.fill(c, 14) for c in categories])
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.5, alpha=0.3)
    # Headroom for the bar_label text sitting just above the tallest bar, so it clears the
    # panel title rather than being clipped by it.
    ax.margins(y=0.12)
    if no_skill is not None:
        ax.axhline(no_skill, linestyle="--", linewidth=1.0, color="#444444", zorder=0)
    if legend:
        ax.legend(loc="upper right", frameon=False, fontsize=9)


def pin_summary(pins: dict[str, str], run_sets: list[RunSet], cohort: str) -> str:
    """The suptitle: the pins, offset(s) and cohort, so the PNG explains itself without the CSV.

    The cohort belongs here rather than in a caption: it decides which patients the
    prevalence is measured over, and prevalence is the denominator of every lift on the page.
    """
    offsets = sorted({e.offset for run in run_sets for e in run.endpoints})
    offset_text = f"+{offsets[0]} min" if len(offsets) == 1 else f"offsets {offsets} min (differ)"
    return (
        f"{pins['ews_model']} {pins['score_kind']} score, {pins['aggregation']} aggregation, "
        f"mask {pins['mask_id']}, {offset_text}, {cohort} cohort"
    )


def strategies_figure(
    shown: pl.DataFrame, run_sets: list[RunSet], metric: str, level: float | None,
    endpoints: list[str], pins: dict[str, str], cohort: str, share_y: bool,
    figsize: tuple[float, float],
) -> plt.Figure:
    """Rows = repair family, columns = dataset. The pinned family is `none` in each row.

    `none (norm)` - no repair, the normalized score - is a bar of both rows, see `collect`.
    """
    fig, axes = plt.subplots(
        2, len(run_sets), figsize=figsize, squeeze=False, sharey="row" if share_y else False,
    )
    groups_by_dim = {
        dim: ordered(shown.filter(family_rows(dim))[dim].unique().to_list(), STRATEGY_ORDER[dim])
        for dim in STRATEGY_DIMS
    }
    width = bar_width(max(len(groups) for groups in groups_by_dim.values()))
    for row, dim in enumerate(STRATEGY_DIMS):
        groups = groups_by_dim[dim]
        for col, run in enumerate(run_sets):
            ax = axes[row][col]
            panel = shown.filter(
                (pl.col("metric") == metric) & family_rows(dim)
                & (pl.col("dataset_label") == run.label)
            )
            grouped_bars(ax, panel, dim, groups, endpoints, family_colors(groups, dim), width)
            style_panel(
                ax, f"{run.label} - {DIM_LABELS[dim]}",
                METRIC_LABELS.get(metric, metric) if col == 0 else "",
                endpoints, level, legend=(col == 0),
            )
    fig.suptitle(pin_summary(pins, run_sets, cohort), fontsize=10, color="#666666")
    fig.tight_layout()
    return fig


def datasets_figure(
    shown: pl.DataFrame, run_sets: list[RunSet], metrics: tuple[str, ...],
    levels: dict[str, float | None], endpoints: list[str], pins: dict[str, str],
    cohort: str, share_y: bool, figsize: tuple[float, float],
) -> plt.Figure:
    """One panel per metric. Bars = datasets, on untouched data (imputation=none, gap=none)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, squeeze=False, sharey=share_y)
    labels = [run.label for run in run_sets]
    lift_only = all(m.endswith("_lift") for m in metrics)
    for col, metric in enumerate(metrics):
        ax = axes[0][col]
        panel = shown.filter(
            (pl.col("metric") == metric) & (pl.col("imputation_strategy") == NA)
            & (pl.col("gap_strategy") == NA)
        )
        grouped_bars(ax, panel, "dataset_label", labels, endpoints,
                     bar_colors(len(labels), DATASET_COLORS), bar_width(len(labels)))
        ylabel = LIFT_LABEL if lift_only else METRIC_LABELS.get(metric, metric)
        style_panel(ax, METRIC_LABELS.get(metric, metric), ylabel, endpoints,
                    levels.get(metric), legend=(col == 0))
    fig.suptitle(pin_summary(pins, run_sets, cohort), fontsize=10, color="#666666")
    fig.tight_layout()
    return fig


def figure_stem(mode: str, metrics: tuple[str, ...], pins: dict[str, str], offsets: list[int],
                cohort: str) -> str:
    """The filename a slice earns, so a directory listing reads without opening anything.
    """
    offset_text = "-".join(str(o) for o in offsets)
    parts = [mode, "-".join(metrics), pins["ews_model"], f"{offset_text}min", cohort]
    parts += [
        value for dim, default in (
            ("mask_id", "none"), ("score_kind", "raw"), ("aggregation", "mean"),
        )
        if (value := pins[dim]) != default
    ]
    return "_".join(parts)


def write_outputs(
    fig: plt.Figure, shown: pl.DataFrame, out_dir: Path, stem: str, dpi: int,
) -> Path:
    """PNG at the given resolution, plus the exact drawn numbers as CSV.

    Both share the stem, so one slice's files sort together in a directory holding many.
    """
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    (out_dir / f"{stem}.csv").write_text(shown.write_csv())

    return png_path


def main():
    parser = argparse.ArgumentParser(
        description="Compare Stage B runs across datasets: strategy costs, or raw datasets"
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help=f"Run roots to compare, either <config> or its {PRED_UTIL} level "
             f"(e.g. {DEFAULT_RUNS_DIR}/mcmed_full_run)"
    )
    parser.add_argument(
        "--mode",
        choices=("strategies", "datasets"),
        default="strategies",
        help="strategies: a strategy x dataset grid (default). datasets: the datasets "
             "against each other on untouched data"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="auprc_lift",
        help=f"Metric plotted by --mode strategies (default: auprc_lift; one of "
             f"{', '.join(METRIC_CHOICES)})"
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DATASET_METRICS),
        help=f"Metrics that become the panels of --mode datasets "
             f"(default: {' '.join(DATASET_METRICS)}; ignored by --mode strategies)"
    )
    parser.add_argument(
        "--ews",
        type=str,
        default="NEWS",
        help="Which score to compare (default: NEWS)"
    )
    parser.add_argument(
        "--score-kind",
        type=str,
        default="raw",
        help="raw or norm (default: raw)"
    )
    parser.add_argument(
        "--aggregation",
        type=str,
        default="mean",
        help="How a trajectory is summarised (default: mean)"
    )
    parser.add_argument(
        "--mask",
        type=str,
        default="none",
        help="Which mask arm to read (default: none - the observed data)"
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Minutes of trajectory each score has seen (default: the largest offset the "
             "run has, i.e. the whole trajectory)"
    )
    parser.add_argument(
        "--cohort",
        type=str,
        default=REACHING_END_COHORT,
        help=f"reaching_end: only the patients present at the largest offset, so every --offset "
             f"holds the same patients and two offsets are comparable. reaching_t: everyone "
             f"present at --offset, a larger population whose prevalence drifts with it "
             f"(default: {REACHING_END_COHORT}; identical to reaching_t at the largest "
             f"offset)"
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        default=None,
        help="Endpoints on the x axis and their order (default: every endpoint any run has)"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help=f"Where the figure is written (default: {DEFAULT_COMPARISONS_DIR}/<timestamp>)"
    )
    parser.add_argument(
        "--share-y",
        action="store_true",
        help="One y scale per row, so a magnitude gap between datasets is readable "
             "(default: one scale per panel)"
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        default=None,
        metavar=("W", "H"),
        help="Figure size in inches (default: 16x10 for strategies, 16x6 for datasets)"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DPI,
        help=f"Resolution of the PNG (default: {DPI})"
    )
    args = parser.parse_args()

    metric = args.metric
    metrics = tuple(args.metrics) if args.mode == "datasets" else (metric,)
    unknown = [m for m in metrics if m not in METRIC_CHOICES]
    if unknown:
        raise SystemExit(f"Unknown metric(s) {unknown} - pick from {', '.join(METRIC_CHOICES)}.")

    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Runs: {len(args.runs)} roots -> {out_dir}")
    seen_labels: set[str] = set()
    run_sets = []
    for root in args.runs:
        run = load_run_set(root, seen_labels, args.offset, args.cohort, args.endpoints)
        print(f"  {run.label:<20} {run.root / PRED_UTIL}")
        for endpoint in run.endpoints:
            print(f"    {endpoint.stem:<18} {endpoint.path.name}  offset {endpoint.offset}  "
                  f"cohort {args.cohort}  {endpoint.table.height} rows")
        run_sets.append(run)

    if args.mode == "datasets" and len(run_sets) == 1:
        print("  note: one run root - the dataset comparison has one bar per group")

    offsets = {e.offset for run in run_sets for e in run.endpoints}
    if len(offsets) > 1:
        print(f"  warning: offsets differ ({sorted(offsets)}) - these bars are not the same horizon")

    pins = {
        "ews_model": args.ews, "mask_id": args.mask,
        "score_kind": args.score_kind, "aggregation": args.aggregation,
    }
    check_selection(run_sets, metrics, pins)

    endpoints = args.endpoints or ordered(
        sorted({e.stem for run in run_sets for e in run.endpoints}), tuple(ENDPOINT_LABELS)
    )
    endpoint_labels = [label_for(ENDPOINT_LABELS, e) for e in endpoints]

    # With --score-kind norm the `none` bar already is the normalized, unrepaired score - a
    # `none (norm)` bar beside it would only draw the same number twice.
    norm_baseline = args.mode == "strategies" and args.score_kind != NORM_KIND
    if args.mode == "strategies" and not norm_baseline:
        print(f"  note: --score-kind {NORM_KIND} - the 'none' bar is the normalized baseline, "
              f"no separate '{NORM_BASELINE}' bar")
    shown = collect(run_sets, pins, metrics, norm_baseline)
    print(f"\nSelection: {args.ews} {args.score_kind} / {args.aggregation}, mask {args.mask} "
          f"-> {shown.height} rows")
    # Checked against what is actually plotted, not the whole single-arm frame: --mode
    # datasets only ever draws the (none, none) baseline, so a metric null under `mean`
    # imputation must not block a comparison that never looks at `mean` imputation.
    plotted = shown if args.mode == "strategies" else shown.filter(
        (pl.col("imputation_strategy") == NA) & (pl.col("gap_strategy") == NA)
    )
    check_metrics(plotted, metrics)

    if args.mode == "strategies":
        level = no_skill_levels(run_sets[0].endpoints[0].eval_cfg).get(metric)
        print(f"Metric: {METRIC_LABELS.get(metric, metric)} "
              f"(no-skill {level if level is not None else 'not a constant - see the CSV'})")
        figsize = tuple(args.figsize) if args.figsize else FIGSIZE["strategies"]
        fig = strategies_figure(shown, run_sets, metric, level, endpoint_labels, pins,
                                 args.cohort, args.share_y, figsize)
    else:
        levels = no_skill_levels(run_sets[0].endpoints[0].eval_cfg)
        figsize = tuple(args.figsize) if args.figsize else FIGSIZE["datasets"]
        fig = datasets_figure(shown, run_sets, metrics, levels, endpoint_labels, pins,
                               args.cohort, args.share_y, figsize)

    stem = figure_stem(args.mode, metrics, pins, sorted(offsets), args.cohort)
    png_path = write_outputs(fig, shown, out_dir, stem, args.dpi)
    print(f"Figure: {png_path} ({png_path.stat().st_size / 1e6:.1f} MB, {args.dpi} dpi)")
    print(f"Summary: {shown.height} rows -> {out_dir / f'{stem}.csv'}")

    manifest_path = update_manifest(out_dir, stem, {
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": args.mode,
        "pins": pins,
        "cohort": args.cohort,
        "offset_min": sorted(offsets),
        "metrics": list(metrics),
        "norm_baseline": norm_baseline,
        "endpoints": endpoints,
        "runs": {
            run.label: {e.stem: str(e.path) for e in run.endpoints} for run in run_sets
        },
    })
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
