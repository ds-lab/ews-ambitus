"""Stage C data layer for the paired contrasts Stage B writes next to its metrics.

Pure polars, like runs.py: the labels, the colour order and the table live here,
so contrasts_html.py only draws. runs.py reads the file, so nothing here imports runs.py. See evaluation/contrasts.py for what a row means.
"""

from pathlib import Path

import polars as pl

from ews_eval.cache import parse_strategy
from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.triage import TRIAGE_AGG
from ews_eval.evaluation.windowing import EXPANDING_LABEL, parse_value_col

CONTRASTS_FILE = "contrasts.parquet"

# Okabe-Ito without its yellow and sky blue: the yellow falls out of the lightness band on
# a white page, the sky blue sits too close to the blue. Checked with the dataviz palette
# validator (CVD and normal-vision separation pass; orange and pink are below 3:1 against
# white, which the table under the charts relieves). Five slots - a family set needs one per
# distinct pair of arms, which is five per EWS in the planned config.
PAIR_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]
# a sixth pair and beyond: one neutral, not a generated hue
OTHER_COLOR = "#7a7a7a"


def load_contrasts(run_dir: str | Path) -> pl.DataFrame | None:
    """`contrasts.parquet` of a Stage B run, or None when the run had no contrasts."""
    path = Path(run_dir) / CONTRASTS_FILE
    return pl.read_parquet(path) if path.exists() else None


def arm_short(label: str, with_ews: bool = False) -> str:
    """`NEWS|none|forward|assume-worst|score_raw_max_none` -> `forward + max (assume-worst)`.

    The mask is left out - every arm of a contrast is unmasked - and so is the EWS, unless
    the two arms of a pair differ in it (`with_ews`): a per-EWS section shows one EWS.
    """
    ews, _mask, imputation, gap, value_col = label.split("|")
    parsed = parse_value_col(value_col)
    name = parsed["aggregation"]
    if name != TRIAGE_AGG and parse_strategy(imputation) is not None:
        name = f"{imputation} + {name}"
    if parsed["score_kind"] != "raw":
        name += f" {parsed['score_kind']}"
    if parsed["window"] != EXPANDING_LABEL:
        name += f" {parsed['window']}"
    if parse_strategy(gap) is not None:
        name += f" ({gap})"
    return f"{ews} {name}" if with_ews else name


def pair_label(arm_a: str, arm_b: str) -> str:
    with_ews = arm_a.split("|")[0] != arm_b.split("|")[0]
    return f"{arm_short(arm_a, with_ews)} − {arm_short(arm_b, with_ews)}"


def with_labels(contrasts: pl.DataFrame) -> pl.DataFrame:
    """Adds `pair`, `color`, `family_label` and `level_label`.

    The colour follows the pair of arms, so a pair tested in several families is one colour
    everywhere. Pairs take the palette in the order the families list them, counted within
    one `ews_model` value - the unit the section shows at once. That order is the same for
    every EWS, so switching EWS repaints nothing, and the across-EWS family gets the palette
    from its start rather than its leftovers. The levels of a family that varies the offset
    read `T=<min>`.
    """
    over_offsets = (
        contrasts.group_by("family")
        .agg(pl.col(OFFSET_COL).n_unique().alias("k"))
        .filter(pl.col("k") > 1)["family"]
    )
    frame = contrasts.with_columns(
        pair=pl.struct("arm_a", "arm_b").map_elements(
            lambda arms: pair_label(arms["arm_a"], arms["arm_b"]), return_dtype=pl.String
        ),
        family_label=pl.col("family").str.replace_all("_", " "),
        level_label=pl.when(pl.col("family").is_in(over_offsets.implode()))
        .then(pl.lit("T=") + pl.col(OFFSET_COL).cast(pl.String))
        .otherwise(pl.col("level")),
    )
    rank = (
        frame.with_row_index("_i")
        .group_by("ews_model", "pair")
        .agg(pl.col("_i").min())
        .with_columns(_rank=pl.col("_i").rank("ordinal").over("ews_model") - 1)
        .select("ews_model", "pair", "_rank")
    )
    return (
        frame.join(rank, on=["ews_model", "pair"], how="left", maintain_order="left")
        .with_columns(
            # a lookup, not when/then: polars evaluates the `then` branch on every row, so
            # indexing the palette there fails as soon as one EWS has a sixth pair
            color=pl.col("_rank").replace_strict(
                dict(enumerate(PAIR_PALETTE)),
                default=OTHER_COLOR,
                return_dtype=pl.String,
            )
        )
        .drop("_rank")
    )


def contrast_table(contrasts: pl.DataFrame) -> pl.DataFrame:
    """The tests as one row each: the confirmatory metric with its p-values,
    every secondary metric's difference and interval alongside.

    `p` is never 0: the observed sample counts as a draw, so it is at least 2 / (draws + 1).
    """
    tests = with_labels(contrasts)
    keys = ["family", "ews_model", "level", OFFSET_COL]
    confirmatory = tests.filter(pl.col("role") == "confirmatory")
    if confirmatory.height == 0:
        return confirmatory.select(keys)
    metric = confirmatory["metric"][0]
    table = confirmatory.select(
        *keys,
        "pair",
        "n",
        "n_pos",
        pl.col("value_a").alias(f"{metric}_a"),
        pl.col("value_b").alias(f"{metric}_b"),
        pl.col("diff").alias(f"{metric}_diff"),
        pl.col("diff_lo").alias(f"{metric}_lo"),
        pl.col("diff_hi").alias(f"{metric}_hi"),
        "p",
        "p_holm",
        "reject",
        "draws",
    )
    for secondary in tests.filter(pl.col("role") == "secondary")["metric"].unique(
        maintain_order=True
    ):
        table = table.join(
            tests.filter(pl.col("metric") == secondary).select(
                *keys,
                pl.col("diff").alias(f"{secondary}_diff"),
                pl.col("diff_lo").alias(f"{secondary}_lo"),
                pl.col("diff_hi").alias(f"{secondary}_hi"),
            ),
            on=keys,
            how="left",
            nulls_equal=True,
        )
    return table
