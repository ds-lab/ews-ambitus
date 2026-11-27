"""Missingness and measured values of positive against negative encounters, across datasets.

`missingness_analysis` runs once per run root and endpoint and writes, under
`<run root>/missingness/<endpoint>/<timestamp>/`, the missingness shift
(`missingness_shift.csv`, from `ews_eval.evaluation.missingness_shift`), imperfekt's group
comparison (`group_comparison/`) and a manifest pointing at the analysis frame in the cache.
This module puts the newest of those runs of several run roots side by side; it never reruns
the analysis.

Three subcommands:

  shift    Cliff's delta of the share of missing slots per vital x endpoint, one heatmap panel
           per dataset, under each delta the mean share missing (positives / negatives); plus
           the combined `missingness_shift.csv` rows as `missingness_shift_table.csv`.
  values   The same for the measured values: Cliff's delta of each encounter's mean value,
           from imperfekt's `comparisons.csv` (aspect `preliminary`, metric `value_mean`).
           imperfekt signs delta against label 0, so the sign is flipped to read positive
           minus negative; Holm over the vitals of one endpoint. Writes `values_shift.csv`
           and a heatmap.
  density  Measured slots per encounter in [t0, T_max] (slots with at least one EWS vital),
           binned 1-2 / 3-4 / 5-9 / >=10, with the endpoint's prevalence per bin. Writes
           `measurement_density.csv`. Reads the analysis frame from the Stage A cache.

`uv run python -m ews_eval.extras.missingness_comparison shift outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run`
`uv run python -m ews_eval.extras.missingness_comparison values outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run`
`uv run python -m ews_eval.extras.missingness_comparison density outputs/runs/nemsis_full_run outputs/runs/mimic_ed_full_run`"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib

# A figure is written, never shown.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 - the backend has to be set first
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from ews_eval.data.contract import CLOCK_COL, EWS_VITAL_COLS, ID_COL, LABEL_COL  # noqa: E402
from ews_eval.evaluation.contrasts import holm  # noqa: E402
from ews_eval.evaluation.missingness_shift import SHIFT_FILE, missingness_shift  # noqa: E402
from ews_eval.extras.runs import (  # noqa: E402
    ENDPOINT_KINDS,
    comparison_dir,
    endpoint_kind,
    short_dataset_label,
)

# embed TrueType (Type 42) fonts in the PDF: publishers often refuse matplotlib's default Type 3
plt.rcParams["pdf.fonttype"] = 42

MISSINGNESS = "missingness"
MANIFEST_FILE = "manifest.json"
COMPARISONS_FILE = Path("group_comparison") / "comparisons.csv"
DESCRIPTIVES_FILE = Path("group_comparison") / "descriptives.csv"
VALUE_METRIC = "value_mean"

KINDS = ENDPOINT_KINDS
KIND_LABELS = {
    "mortality": "Mortality",
    "sepsis": "Sepsis",
    "icu": "ICU",
}
# short x labels of the heatmap, so they fit the narrow cells without rotation
HEATMAP_KIND_LABELS = {
    **KIND_LABELS,
    "mortality": "Mort.",
}
VITAL_ORDER = ["rr", "hr", "sbp", "o2sat", "temp", "avpu", "gcs"]
VITAL_LABELS = {
    "rr": "RR",
    "hr": "HR",
    "sbp": "SBP",
    "o2sat": "SpO₂",
    "temp": "Temp",
    "avpu": "AVPU",
    "gcs": "GCS",
}
# decimals of the per-label means in the values heatmap: whole beats for HR and SBP, tenths
# where the differences are small on the vital's scale
MEAN_DIGITS = {
    "rr": 1,
    "hr": 0,
    "sbp": 0,
    "o2sat": 1,
    "temp": 1,
    "avpu": 2,
    "gcs": 1,
}
ALPHA = 0.05
COLOR_LIMIT = 0.6
DPI = 600

# upper bounds of the bins of measured slots; the last bin is open
SLOT_BIN_UPPER = [2, 4, 9]
BIN_LABELS = ["1–2", "3–4", "5–9", "≥10"]


def missingness_endpoints(root: Path, endpoints: list[str] | None) -> list[str]:
    """The endpoints a run root has missingness runs for, restricted to `endpoints` if given.

    One endpoint per kind: a heatmap column is a kind, so two mortality endpoints of one run
    root (e.g. with and without cardiac-arrest patients) would claim the same cell.
    """
    directory = Path(root) / MISSINGNESS
    found = sorted(path.name for path in directory.iterdir() if path.is_dir())
    if endpoints is not None:
        found = [endpoint for endpoint in found if endpoint in endpoints]
    kinds = [endpoint_kind(endpoint) for endpoint in found]
    duplicated = sorted({kind for kind in kinds if kinds.count(kind) > 1})
    if duplicated:
        raise SystemExit(
            f"{directory} holds several endpoints of kind {duplicated}: {found} - pick one per "
            f"kind with --endpoints."
        )
    return found


def newest_missingness_run(root: Path, endpoint: str, required: str | Path) -> Path | None:
    """The latest missingness run of one endpoint that carries `required`, or None.

    Timestamps sort lexically in time order; a run that crashed before writing `required`
    does not count.
    """
    candidates = sorted(
        run_dir
        for run_dir in (Path(root) / MISSINGNESS / endpoint).iterdir()
        if (run_dir / required).exists()
    )
    return candidates[-1] if candidates else None


def sort_rows(table: pl.DataFrame, datasets: list[str]) -> pl.DataFrame:
    """Datasets in the order the run roots were given, then the kinds, then the vitals."""
    return (
        table.with_columns(
            dataset_order=pl.col("dataset").replace_strict(
                {dataset: index for index, dataset in enumerate(datasets)}
            ),
            kind_order=pl.col("kind").replace_strict(
                {kind: index for index, kind in enumerate(KINDS)}
            ),
            vital_order=pl.col("variable").replace_strict(
                {vital: index for index, vital in enumerate(VITAL_ORDER)}
            ),
        )
        .sort("dataset_order", "kind_order", "vital_order")
        .drop("dataset_order", "kind_order", "vital_order")
    )


def collect_shift(roots: list[Path], endpoints: list[str] | None) -> pl.DataFrame:
    """Every run root's newest `missingness_shift.csv` per endpoint, with dataset and kind."""
    frames = []
    datasets = []
    for root in roots:
        for endpoint in missingness_endpoints(root, endpoints):
            run_dir = newest_missingness_run(root, endpoint, SHIFT_FILE)
            if run_dir is None:
                print(f"  {root} {endpoint}: no {SHIFT_FILE} yet - left out")
                continue
            dataset = short_dataset_label(run_dir)
            if dataset not in datasets:
                datasets.append(dataset)
            frames.append(
                pl.read_csv(run_dir / SHIFT_FILE)
                .filter(pl.col("variable").is_in(VITAL_ORDER))
                .with_columns(
                    dataset=pl.lit(dataset),
                    kind=pl.lit(endpoint_kind(endpoint)),
                    run=pl.lit(str(run_dir)),
                )
            )
    if not frames:
        raise SystemExit(f"No {SHIFT_FILE} under any of {roots} - run missingness_analysis first.")
    return sort_rows(pl.concat(frames, how="diagonal_relaxed"), datasets).select(
        "dataset",
        "kind",
        "variable",
        "n_pos",
        "n_neg",
        "missing_pos_pct",
        "missing_neg_pct",
        "cliffs_delta",
        "delta_lo",
        "delta_hi",
        "p",
        "p_holm",
        "run",
    )


def value_shift(comparisons: pl.DataFrame, descriptives: pl.DataFrame) -> pl.DataFrame:
    """Cliff's delta of the encounter mean values, positive minus negative, with Holm and the
    mean of the encounter means per label - one row per vital of one endpoint."""
    rows = comparisons.filter(
        (pl.col("aspect") == "preliminary")
        & (pl.col("metric") == VALUE_METRIC)
        & pl.col("variable").is_in(VITAL_ORDER)
        & pl.col("p_value").is_not_null()
    )
    # per label the mean of the encounter means - the quantity the test compares
    means = (
        descriptives.filter(
            (pl.col("aspect") == "preliminary") & (pl.col("metric") == VALUE_METRIC)
        )
        .select(
            "variable",
            pl.col("group").cast(pl.String),
            "mean",
        )
        .pivot(
            on="group",
            index="variable",
            values="mean",
        )
        .select(
            "variable",
            mean_pos=pl.col("1"),
            mean_neg=pl.col("0"),
        )
    )
    return rows.select(
        "variable",
        # imperfekt: label 0 against label 1; here positive against negative
        cliffs_delta=-pl.col("effect_size"),
        p_holm=pl.Series(holm(rows["p_value"].to_numpy())),
    ).join(
        means,
        on="variable",
        how="left",
    )


def collect_values(roots: list[Path], endpoints: list[str] | None) -> pl.DataFrame:
    """`value_shift` of every run root's newest group comparison per endpoint."""
    frames = []
    datasets = []
    for root in roots:
        for endpoint in missingness_endpoints(root, endpoints):
            run_dir = newest_missingness_run(root, endpoint, COMPARISONS_FILE)
            if run_dir is None:
                print(f"  {root} {endpoint}: no group comparison yet - left out")
                continue
            dataset = short_dataset_label(run_dir)
            if dataset not in datasets:
                datasets.append(dataset)
            shift = value_shift(
                pl.read_csv(run_dir / COMPARISONS_FILE, infer_schema_length=None),
                pl.read_csv(run_dir / DESCRIPTIVES_FILE, infer_schema_length=None),
            )
            frames.append(
                shift.with_columns(
                    dataset=pl.lit(dataset),
                    kind=pl.lit(endpoint_kind(endpoint)),
                    run=pl.lit(str(run_dir)),
                )
            )
    if not frames:
        raise SystemExit(f"No group comparison under any of {roots} - run missingness_analysis.")
    return sort_rows(pl.concat(frames), datasets)


def heatmap(
    table: pl.DataFrame,
    second_line: Callable[[dict], str | None],
    colorbar_label: str,
    path: Path,
) -> None:
    """Cliff's delta per vital x endpoint kind, one panel per dataset, as PNG and vector PDF.

    The star marks p_holm < ALPHA; `second_line(row)` prints a readable scale under each
    delta (None leaves it out).
    """
    datasets = list(dict.fromkeys(table["dataset"].to_list()))
    vitals = [vital for vital in VITAL_ORDER if vital in table["variable"].to_list()]
    fig, axes = plt.subplots(
        1,
        len(datasets),
        # drawn near a printed column width, so the cell text stays legible
        figsize=(0.6 + 1.5 * len(datasets), 0.31 * len(vitals) + 0.9),
        sharey=True,
        gridspec_kw={
            "width_ratios": [
                table.filter(pl.col("dataset") == dataset)["kind"].n_unique()
                for dataset in datasets
            ],
            "wspace": 0.03,
        },
    )
    axes = np.atleast_1d(axes)
    for axis, dataset in zip(axes, datasets):
        rows = table.filter(pl.col("dataset") == dataset)
        kinds = [kind for kind in KINDS if kind in rows["kind"].to_list()]
        # vitals x endpoints, NaN where the dataset does not carry the vital
        values = np.full((len(vitals), len(kinds)), np.nan)
        for row in rows.iter_rows(named=True):
            values[vitals.index(row["variable"]), kinds.index(row["kind"])] = row["cliffs_delta"]
        # one vector rectangle per cell, centred on the integer indices like imshow; an image
        # would be embedded in the PDF as a few pixels that viewers blur. The white edges
        # separate the cells
        image = axis.pcolormesh(
            np.arange(len(kinds) + 1) - 0.5,
            np.arange(len(vitals) + 1) - 0.5,
            np.ma.masked_invalid(values),
            cmap="RdBu_r",
            vmin=-COLOR_LIMIT,
            vmax=COLOR_LIMIT,
            edgecolors="white",
            linewidth=0.8,
        )
        # first vital at the top, as imshow would draw it
        axis.invert_yaxis()
        axis.set_facecolor("#f0f0f0")
        for row in rows.iter_rows(named=True):
            vital_index, kind_index = vitals.index(row["variable"]), kinds.index(row["kind"])
            significant = row["p_holm"] < ALPHA
            text_color = "white" if abs(row["cliffs_delta"]) > 0.4 else "black"
            axis.text(
                kind_index,
                vital_index - 0.17,
                f"{row['cliffs_delta']:.2f}".replace("-", "−") + ("*" if significant else ""),
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )
            scale_text = second_line(row)
            if scale_text is None:
                continue
            axis.text(
                kind_index,
                vital_index + 0.23,
                scale_text,
                ha="center",
                va="center",
                fontsize=6,
                color=text_color,
            )
        axis.set_xticks(
            range(len(kinds)),
            [HEATMAP_KIND_LABELS[kind] for kind in kinds],
            fontsize=7.5,
        )
        # vertical vital labels, so the left margin stays narrow
        axis.set_yticks(
            range(len(vitals)),
            [VITAL_LABELS[vital] for vital in vitals],
            fontsize=7,
            rotation=90,
            va="center",
        )
        axis.set_title(dataset, fontsize=8.5)
        axis.tick_params(length=0, pad=1.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    # a thin colour bar: the values are printed in every cell, the bar only keys the colours;
    # as tall as the panels (a large aspect lets shrink=1 set the length), with upright tick
    # labels turned by 90 degrees so the bar stays narrow
    colorbar = fig.colorbar(image, ax=axes, fraction=0.027, pad=0.015, aspect=44, shrink=1.0)
    colorbar.set_label(colorbar_label, fontsize=7.5)
    colorbar.ax.tick_params(labelsize=7, length=2)
    for label in colorbar.ax.get_yticklabels():
        label.set_rotation(90)
        label.set_verticalalignment("center")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.01)
    # the dpi of the PDF only sets the resolution of the colour bar gradient, which
    # matplotlib rasterizes
    fig.savefig(path.with_suffix(".pdf"), dpi=DPI, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"  wrote {path} and .pdf")


def missing_share_text(row: dict) -> str | None:
    """Mean share of slots missing, positives / negatives."""
    if row["missing_pos_pct"] is None:
        return None
    return f"{row['missing_pos_pct']:.0f}/{row['missing_neg_pct']:.0f}%"


def mean_value_text(row: dict) -> str | None:
    """Mean of the encounter means, positives / negatives, in the vital's own unit."""
    if row["mean_pos"] is None or row["mean_neg"] is None:
        return None
    digits = MEAN_DIGITS[row["variable"]]
    return f"{row['mean_pos']:.{digits}f}/{row['mean_neg']:.{digits}f}"


def analysis_frame(run_dir: Path) -> tuple[pl.DataFrame, int]:
    """The cached frame a missingness run analysed (cohort rows with their label) and its T_max."""
    analysis = json.loads((run_dir / MANIFEST_FILE).read_text())["analysis"]
    return pl.read_parquet(analysis["path"]), analysis["max_offset_min"]


def cut_to_t_max(frame: pl.DataFrame, max_offset: int) -> pl.DataFrame:
    """The encounters observed up to t0 + T_max, and only their rows up to it - the cut
    `missingness_analysis` applies before its statistics."""
    t0 = pl.col(CLOCK_COL).min().over(ID_COL)
    t_end = pl.col(CLOCK_COL).max().over(ID_COL)
    return frame.filter(t0 + pl.duration(minutes=max_offset) <= t_end).filter(
        pl.col(CLOCK_COL) <= t0 + pl.duration(minutes=max_offset)
    )


def measured_slots(frame: pl.DataFrame, max_offset: int) -> pl.DataFrame:
    """One row per analysed encounter: its label and its slots with any EWS vital up to T_max."""
    vitals = [column for column in EWS_VITAL_COLS if column in frame.columns]
    return (
        cut_to_t_max(frame, max_offset)
        .group_by(ID_COL)
        .agg(
            pl.col(LABEL_COL).first(),
            slots=pl.any_horizontal(pl.col(vitals).is_not_null()).sum(),
        )
    )


def density_table(encounters: pl.DataFrame, dataset: str, kind: str) -> pl.DataFrame:
    """Encounters, share and prevalence per bin of measured slots, for one endpoint."""
    overall = encounters[LABEL_COL].mean()
    # the bin index of each encounter: how many upper bounds its slot count exceeds
    bins = encounters.with_columns(
        bin=sum((pl.col("slots") > upper).cast(pl.Int64) for upper in SLOT_BIN_UPPER)
    )
    return (
        bins.group_by("bin")
        .agg(
            encounters=pl.len(),
            positives=pl.col(LABEL_COL).sum().cast(pl.Int64),
            prevalence=pl.col(LABEL_COL).mean(),
        )
        .sort("bin")
        .select(
            dataset=pl.lit(dataset),
            kind=pl.lit(kind),
            bin=pl.col("bin"),
            bin_label=pl.col("bin").replace_strict(dict(enumerate(BIN_LABELS))),
            encounters=pl.col("encounters"),
            share_pct=100 * pl.col("encounters") / encounters.height,
            positives=pl.col("positives"),
            prevalence_pct=100 * pl.col("prevalence"),
            overall_prevalence_pct=pl.lit(100 * overall),
            relative_prevalence=pl.col("prevalence") / overall,
        )
    )


def collect_density(roots: list[Path], endpoints: list[str] | None) -> pl.DataFrame:
    frames = []
    for root in roots:
        for endpoint in missingness_endpoints(root, endpoints):
            run_dir = newest_missingness_run(root, endpoint, MANIFEST_FILE)
            if run_dir is None:
                print(f"  {root} {endpoint}: no missingness run yet - left out")
                continue
            frame, max_offset = analysis_frame(run_dir)
            frames.append(
                density_table(
                    measured_slots(frame, max_offset),
                    dataset=Path(root).name,
                    kind=endpoint_kind(endpoint),
                )
            )
    return pl.concat(frames).sort("dataset", "kind", "bin")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Missingness and measured values of positive vs negative encounters, "
        "across the newest missingness runs of several run roots"
    )
    parser.add_argument(
        "command",
        choices=("shift", "values", "density"),
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, e.g. outputs/runs/nemsis_full_run",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        default=None,
        help="Only these endpoints (default: every endpoint with a missingness run)",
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

    if args.command == "shift":
        table = collect_shift(roots, args.endpoints)
        table.write_csv(out_dir / "missingness_shift_table.csv")
        heatmap(table, missing_share_text, "Cliff's δ", out_dir / "missingness_heatmap.png")
        written = out_dir / "missingness_shift_table.csv"
    elif args.command == "values":
        table = collect_values(roots, args.endpoints)
        table.write_csv(out_dir / "values_shift.csv")
        heatmap(table, mean_value_text, "Cliff's δ (values)", out_dir / "values_heatmap.png")
        written = out_dir / "values_shift.csv"
    else:
        table = collect_density(roots, args.endpoints)
        written = out_dir / "measurement_density.csv"
        table.write_csv(written)
        with pl.Config(tbl_rows=-1, float_precision=2):
            print(
                table.select(
                    "dataset",
                    "kind",
                    "bin_label",
                    "share_pct",
                    "prevalence_pct",
                    "relative_prevalence",
                )
            )
    print(f"wrote {written}")


if __name__ == "__main__":
    main()
