"""
Triage baseline: the score a single assessment gives, next to the scores aggregated over time.

At each offset T a patient's triage set is the *first* recorded value of every vital the
ruleset reads, within [t0, t0 + T] - what a crew would have written down as the initial
vitals by then - scored once. Against the time-aggregated scores at the same T it isolates
what repeated measurement adds: both see the same stretch of the trajectory, and a vital
that arrives late counts for both as soon as it arrives.

The rows follow `windowing.summarize_windows` exactly - same t0, same end, an offset only
while the mission is still running - and the triage set is built from the unmasked cohort,
so it is evaluated on the same patients as every mask x imputation x gap combination and
computed once per EWS rather than once per combination.
"""
from datetime import datetime

import polars as pl

from ews_eval.contract import OFFSET_COL, score_col
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.windowing import EXPANDING_LABEL, TRIAGE_AGG, VALUE_COL_FMT
from ews_eval.scoring.ews import required_parameters, score_ews

__all__ = ["TRIAGE_AGG", "triage_columns", "triage_windows"]

_T0, _END, _TARGET = "_t0", "_t_end", "_target"

# Each distinct set of first values is scored once, under its own id at one shared clock
_SET_ID = "_set_id"
_SET_CLOCK = datetime(2000, 1, 1)


def triage_columns(normalize: bool) -> dict[str, str]:
    """Score kind -> the value column the triage baseline emits."""
    kinds = ["raw", "norm"] if normalize else ["raw"]
    return {kind: VALUE_COL_FMT.format(kind=kind, agg=TRIAGE_AGG, size=EXPANDING_LABEL) for kind in kinds}


def triage_windows(
    aligned_cohort: pl.DataFrame,
    ews_model: str,
    offsets: list[int],
    normalize: bool = False,
    gap_strategy: str | None = None,
) -> pl.DataFrame:
    """One row per (patient, offset) with the triage score, shaped like `summarize_windows`.

    Args:
        aligned_cohort: the unmasked cohort joined to its labels - `patient_id`, `clock`,
            `label` and the vitals.
        ews_model: ruleset to score with.
        offsets: minutes since t0, as `windowing.time_offsets` expands them.
        normalize: also emit the normalized score, as Stage A does under `normalize: true`.
        gap_strategy: how a vital not recorded by T is scored, as in Stage A (None: it
            adds nothing). Matching the gap strategy of a time-aggregated arm is what makes
            the two differ only in repeated measurement - a gap strategy fills what is
            still missing, and imputation has nothing to fill in a set of first values.

    Returns:
        `patient_id`, `offset_min`, `label`, `score_raw_triage_none`
        [+ `score_norm_triage_none`]. A patient without a single required vital by T keeps
        its row with a null score, like an empty window does.
    """
    params = [p for p in required_parameters(ews_model) if p in aligned_cohort.columns]

    anchors = aligned_cohort.sort([ID_COL, CLOCK_COL]).group_by(ID_COL).agg(
        pl.col(CLOCK_COL).min().alias(_T0),
        pl.col(CLOCK_COL).max().alias(_END),
        pl.col(LABEL_COL).first(),
        # first value of each vital and when it was taken
        *[pl.col(p).drop_nulls().first().alias(p) for p in params],
        *[pl.col(CLOCK_COL).filter(pl.col(p).is_not_null()).min().alias(f"_at_{p}") for p in params],
    )
    grid = (
        anchors.join(pl.DataFrame({OFFSET_COL: offsets}, schema={OFFSET_COL: pl.Int64}), how="cross")
        .with_columns((pl.col(_T0) + pl.duration(minutes=pl.col(OFFSET_COL))).alias(_TARGET))
        # the same rule as summarize_windows: no row once the mission is over
        .filter(pl.col(_TARGET) <= pl.col(_END))
        # a vital first recorded after T is not part of the triage set yet
        .with_columns(
            pl.when(pl.col(f"_at_{p}") <= pl.col(_TARGET)).then(pl.col(p)).alias(p) for p in params
        )
    )

    # A first value never changes once it is recorded, so most (patient, offset) rows repeat
    # one set of first values. Every row is scored on its own (no imputation, and the gap
    # strategies fill within the row), so a set always gets the same score: score each
    # distinct set once and join the scores back by the vitals.
    vital_sets = grid.select(params).unique().with_row_index(_SET_ID)
    scored = score_ews(
        vital_sets.select(
            # score_ews keys on (id, clock): one id per set, one clock for all
            pl.col(_SET_ID).cast(pl.String).alias(ID_COL),
            pl.lit(_SET_CLOCK).alias(CLOCK_COL),
            *params,
        ),
        ews_model,
        gap_strategy=gap_strategy,
        normalize=normalize,
    )
    columns = triage_columns(normalize)
    sources = {"raw": score_col(ews_model), "norm": score_col(ews_model, normalized=True)}
    set_scores = vital_sets.join(
        scored.select(
            pl.col(ID_COL).cast(pl.UInt32).alias(_SET_ID),
            *[pl.col(sources[kind]).alias(col) for kind, col in columns.items()],
        ),
        on=_SET_ID,
        how="left",
    ).drop(_SET_ID)
    return (
        grid.select(ID_COL, OFFSET_COL, LABEL_COL, *params)
        # a vital not recorded by T is null in the grid and in its set alike
        .join(set_scores, on=params, how="left", nulls_equal=True)
        .select(ID_COL, OFFSET_COL, LABEL_COL, *columns.values())
        .sort([ID_COL, OFFSET_COL])
    )
