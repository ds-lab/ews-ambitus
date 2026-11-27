import re
from datetime import timedelta

import polars as pl

from ews_eval.contract import OFFSET_COL
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL

# The triage baseline's aggregation (evaluation/triage.py): the first value of every vital up
# to T, scored once. Defined here so this module can name the triage columns it subtracts.
TRIAGE_AGG = "triage"
# latest - triage at the same T: how far the score has moved since the first assessment (the
# delta EWS). A hyphen, not an underscore - parse_value_col splits the column name at "_".
LATEST_MINUS_TRIAGE = "latest-triage"

AGGREGATIONS = (
    "median",
    "mean",
    "max",
    "min",
    "span",
    "ewm",
    "std",
    "latest",
    "meanmax",
    LATEST_MINUS_TRIAGE,
)
# the ones a rolling context computes itself (see _rolling_columns); span follows from max and
# min, meanmax from mean and max, ewm and latest stay on _rolling_expr
ROLLING_AGGREGATIONS = ("mean", "max", "min", "median", "std")

# Column the summarizer emits per (score kind, aggregation).
VALUE_COL_FMT = "score_{kind}_{agg}_{size}"

# The config spells "no window" as "none"; polars needs a duration, so we hand it one
# longer than any mission. A fixed unit, not "100y": ewm_mean_by rejects calendar units.
EXPANDING_LABEL = "none"
EXPANDING_WINDOW = "36500d"

# Internal columns of the offset grid.
_START_COL = "_t0"
_END_COL = "_t_end"
_TARGET_COL = "_target"
_ROW_CLOCK_COL = "_row_clock"  # the right side's asof key, kept out of the output


def parse_value_col(name: str) -> dict[str, str]:
    """Inverse of VALUE_COL_FMT: "score_raw_mean_15m" -> kind, aggregation, window.

    Lives here because this module owns the naming format - the metrics step must not
    re-derive it with its own split().
    """
    parts = name.split("_", 3)
    if len(parts) != 4 or parts[0] != "score":
        raise ValueError(f"not a value column of {VALUE_COL_FMT!r}: {name!r}")
    return {"score_kind": parts[1], "aggregation": parts[2], "window": parts[3]}


def time_offsets(eval_cfg: dict) -> list[int]:
    """Expand `evaluation.time_offsets_range` into the offsets to evaluate.

    `{start: 0, end: 20, step: 5}` -> [0, 5, 10, 15, 20]. The end is inclusive: a
    range of 0..60 step 1 is meant to be every minute of the first hour, not 0..59.
    """
    rng = eval_cfg.get("time_offsets_range")
    if not rng:
        raise SystemExit("Eval config has no `evaluation.time_offsets_range` block.")

    start, end, step = rng.get("start", 0), rng.get("end"), rng.get("step", 1)
    if end is None:
        raise SystemExit("`evaluation.time_offsets_range` needs an `end`.")
    if step <= 0:
        raise SystemExit(f"`evaluation.time_offsets_range.step` must be positive, got {step}.")
    if end < start:
        raise SystemExit(
            f"`evaluation.time_offsets_range`: end ({end}) is before start ({start})."
        )
    return list(range(start, end + 1, step))


_DURATION_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


def _duration(window: str) -> timedelta:
    """A polars-style duration string ("15m", "2h", "1h30m", "36500d") as a timedelta."""
    parts = re.findall(r"(\d+)([smhd])", window)
    if not parts or "".join(n + u for n, u in parts) != window:
        raise ValueError(f"unsupported window {window!r} - use s/m/h/d units, e.g. '15m'")
    return timedelta(**{_DURATION_UNITS[u]: int(n) for n, u in parts})


def _rolling_expr(agg: str, col: str, window_min: str, ewm_half_life: str) -> pl.Expr:
    """Aggregate of (row - window, row] for every row: a 5m window on a 1-minute grid is five
    slots, not six. With slots named by their end (data/timeseries.py) that is exactly the
    readings of the last five minutes.
    summarize_windows only calls for aggregations that are not computed by _rolling_columns, i.e. not the ROLLING_AGGREGATIONS
    """
    score = pl.col(col)
    window = window_min 
    if agg == "max":
        return score.rolling_max_by(CLOCK_COL, window, closed="right")
    if agg == "min":
        return score.rolling_min_by(CLOCK_COL, window, closed="right")
    if agg == "mean":
        return score.rolling_mean_by(CLOCK_COL, window, closed="right")
    if agg == "median":
        return score.rolling_median_by(CLOCK_COL, window, closed="right")
    if agg == "span":
        return score.rolling_max_by(CLOCK_COL, window, closed="right") - score.rolling_min_by(CLOCK_COL, window, closed="right")
    if agg == "std":
        return score.rolling_std_by(CLOCK_COL, window, closed="right")
    if agg == "meanmax":
        return (
            score.rolling_mean_by(CLOCK_COL, window, closed="right")
            + score.rolling_max_by(CLOCK_COL, window, closed="right")
        ) / 2
    if agg == "latest":
        # the most recent observed score within the window - not the current row's value,
        # which is null whenever the grid slot at T happens to hold no measurement
        seen = pl.when(score.is_not_null()).then(pl.col(CLOCK_COL)).forward_fill()
        return pl.when(pl.col(CLOCK_COL) - seen < _duration(window)).then(score.forward_fill())
    if agg == "ewm": # 
        return score.ewm_mean_by(CLOCK_COL, half_life=ewm_half_life).forward_fill()
    raise ValueError(agg)


def _rolling_columns(
    rows: pl.DataFrame,
    score_cols: dict[str, str],
    label: str,
    duration: str,
    aggregation_fcts: list[str],
) -> pl.DataFrame:
    """The ROLLING_AGGREGATIONS, `span` and `meanmax` of one window size, for every score kind
    at once.

    The same (row - window, row] as `_rolling_expr`, but one rolling context partitions the
    rows by patient once, where every `_rolling_expr(...).over(ID_COL)` partitions them again.
    Returns the value columns only, row for row aligned with `rows`.
    """
    needed = [agg for agg in ROLLING_AGGREGATIONS if agg in aggregation_fcts]
    if "span" in aggregation_fcts:
        # span is max - min of the same window; both are computed even when not asked for
        needed = sorted(set(needed) | {"max", "min"})
    if "meanmax" in aggregation_fcts:
        # meanmax is the average of mean and max of the same window, likewise
        needed = sorted(set(needed) | {"mean", "max"})
    if not needed:
        return pl.DataFrame()

    rolled = (
        rows.rolling(
            index_column=CLOCK_COL,
            period=duration,
            closed="right",
            group_by=ID_COL,
        )
        .agg(
            # getattr(pl.col(col), "max")() is pl.col(col).max()
            getattr(pl.col(col), agg)().alias(f"{kind}_{agg}")
            for kind, col in score_cols.items()
            for agg in needed
        )
        # the rolling context returns its groups in its own order, not in the input's
        .sort([ID_COL, CLOCK_COL])
    )
    # (patient, clock) is unique per row, so sorted the same way both line up row for row
    if not (rolled[ID_COL].equals(rows[ID_COL]) and rolled[CLOCK_COL].equals(rows[CLOCK_COL])):
        raise AssertionError("rolling context did not return one row per input row")

    columns = []
    for kind in score_cols:
        for agg in aggregation_fcts:
            name = VALUE_COL_FMT.format(kind=kind, agg=agg, size=label)
            if agg == "span":
                columns.append((pl.col(f"{kind}_max") - pl.col(f"{kind}_min")).alias(name))
            elif agg == "meanmax":
                # stays on the score's scale; null when the window holds no score
                columns.append(((pl.col(f"{kind}_mean") + pl.col(f"{kind}_max")) / 2).alias(name))
            elif agg in ROLLING_AGGREGATIONS:
                columns.append(pl.col(f"{kind}_{agg}").alias(name))
            else:
                continue  # already computed by _rolling_expr above
    return rolled.select(columns)


def _check_cfg(aggregations: list[str]) -> None:
    unknown_agg = [a for a in aggregations if a not in AGGREGATIONS]
    if unknown_agg:
        raise SystemExit(
            f"unknown `evaluation.aggregations`: {unknown_agg} (expected {list(AGGREGATIONS)})"
        )
    if not aggregations:
        raise SystemExit("`evaluation.aggregations` must not be empty.")


def summarize_windows(
    aligned_df: pl.DataFrame,
    score_cols: dict[str, str],
    eval_cfg: dict,
    triage_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Slice every trajectory at the configured offsets and aggregate each window.

    Args:
        aligned_df: scores joined to labels, one row per (patient, clock).
        score_cols: short kind -> column in `aligned_df`, e.g.
            {"raw": "NEWS_total_score", "norm": "NEWS_total_score_normalized"}.
            Both are carried through so the metrics step can pick per metric.
        eval_cfg: the `evaluation` block (aggregations, rolling_window_size,
            time_offsets_range).
        triage_df: the triage baseline of the same EWS and gap strategy, as
            `triage.triage_windows` returns it. Needed only for `latest-triage`, which
            subtracts its `score_{kind}_triage_none` from `latest` at the same offset.

    Returns:
        One row per (patient, offset) with a `score_{kind}_{agg}` column
        each, plus the label. A patient contributes no row for an offset beyond the
        end of its mission - a mission that was already over must not be counted at
        later offsets. A window without a single observed score keeps its row and
        carries a null aggregate, so the cohort size stays independent of the
        imputation and gap strategies under comparison.
    """
    offsets = time_offsets(eval_cfg)
    reported_aggs = list(eval_cfg.get("aggregations") or [])
    # (label for the column name, duration polars gets) - the label is kept so the
    # output reads score_raw_mean_none rather than leaking the 36500d sentinel
    windows = [
        (w, EXPANDING_WINDOW if w == EXPANDING_LABEL else w)
        for w in (eval_cfg.get("rolling_window_size") or [EXPANDING_LABEL])
    ]
    _check_cfg(reported_aggs) # check if configs are valid

    # latest-triage is no window statistic of its own: it is `latest` minus the triage score,
    # so `latest` is computed whenever it is asked for and dropped again unless reported too
    change = LATEST_MINUS_TRIAGE in reported_aggs
    aggregation_fcts = [agg for agg in reported_aggs if agg != LATEST_MINUS_TRIAGE]
    if change and "latest" not in aggregation_fcts:
        aggregation_fcts.append("latest")
    triage_cols = {
        kind: VALUE_COL_FMT.format(kind=kind, agg=TRIAGE_AGG, size=EXPANDING_LABEL)
        for kind in score_cols
    }
    if change:
        if triage_df is None:
            raise ValueError(
                f"`{LATEST_MINUS_TRIAGE}` needs the triage scores - pass `triage_df`"
            )
        absent = [col for col in triage_cols.values() if col not in triage_df.columns]
        if absent:
            raise ValueError(f"the triage frame lacks {absent} for `{LATEST_MINUS_TRIAGE}`")

    missing = [col for col in score_cols.values() if col not in aligned_df.columns]
    if missing:
        raise ValueError(f"score columns not in the aligned frame: {missing}")
    
    # `evaluation.ewm_half_life` fixes it; without it the median step between rows, i.e. the
    # grid interval - which ties the smoothing to the grid (1 minute on a 1-minute grid)
    ewm_half_life = eval_cfg.get("ewm_half_life")
    if ewm_half_life:
        _duration(ewm_half_life)  # validate the spelling up front
    else:
        ewm_half_life = f"{int(aligned_df.select(
            pl.col(CLOCK_COL).diff().over(ID_COL).dt.total_seconds().median()
        ).item())}s"

    # sort for the expressions
    rows = aligned_df.sort([ID_COL, CLOCK_COL])

    # One anchor per patient: where its clock starts, where it ends, and its label. Taken
    # from the whole trajectory, before the rows past the last offset are cut below.
    anchors = rows.group_by(ID_COL).agg(
        pl.col(CLOCK_COL).min().alias(_START_COL),
        pl.col(CLOCK_COL).max().alias(_END_COL),
        pl.col(LABEL_COL).first(),
    )

    # Every window looks back from its row, so a row after the last offset never reaches an
    # evaluated window - aggregating it would only cost time (most of a 120-minute
    # trajectory under a 30-minute evaluation).
    rows = rows.filter(
        pl.col(CLOCK_COL) <= pl.col(CLOCK_COL).min().over(ID_COL) + pl.duration(minutes=max(offsets))
    )

    per_row: list[pl.Expr] = []
    for kind, col in score_cols.items():
        for label, duration in windows:
            for agg in aggregation_fcts:
                if agg in ROLLING_AGGREGATIONS or agg in ("span", "meanmax"):
                    continue  # computed by _rolling_columns below
                per_row.append(
                    _rolling_expr(agg, col, duration, ewm_half_life).over(ID_COL).alias(
                        VALUE_COL_FMT.format(kind=kind, agg=agg, size=label)
                    )
                )

    rows = rows.with_columns(per_row)
    for label, duration in windows:
        rows = rows.hstack(_rolling_columns(rows, score_cols, label, duration, aggregation_fcts))

    grid = (
        anchors.join(pl.DataFrame({OFFSET_COL: offsets}, schema={OFFSET_COL: pl.Int64}), how="cross")
        .with_columns(
            (pl.col(_START_COL) + pl.duration(minutes=pl.col(OFFSET_COL))).alias(_TARGET_COL)
        )
        # the mission was already over at T - excluding it keeps short missions from
        # distorting the later offsets
        .filter(pl.col(_TARGET_COL) <= pl.col(_END_COL))
        .sort(_TARGET_COL)
    )
    
    value_cols = [
        VALUE_COL_FMT.format(kind=kind, agg=agg, size=label)
        for kind in score_cols
        for label, _ in windows
        for agg in aggregation_fcts
    ]
    
    # The last row at or before T carries the aggregate of its whole window, so this
    # one join resolves every offset and every value column at once. Both sides are sorted
    # on the asof key just above, hence within every `by` group too - polars cannot verify
    # that per group and would only warn.
    summarized = grid.join_asof(
        rows.select([ID_COL, pl.col(CLOCK_COL).alias(_ROW_CLOCK_COL), *value_cols])
        .sort(_ROW_CLOCK_COL),
        left_on=_TARGET_COL,
        right_on=_ROW_CLOCK_COL,
        by=ID_COL,
        strategy="backward",
        check_sortedness=False,
    )

    if change:
        # the triage frame has the same (patient, offset) rows; a left join keeps ours either way
        summarized = summarized.join(
            triage_df.select(ID_COL, OFFSET_COL, *triage_cols.values()),
            on=[ID_COL, OFFSET_COL],
            how="left",
        ).with_columns(
            # null when either side is: no score yet, or no vital recorded by T
            (
                pl.col(VALUE_COL_FMT.format(kind=kind, agg="latest", size=label))
                - pl.col(triage_cols[kind])
            ).alias(VALUE_COL_FMT.format(kind=kind, agg=LATEST_MINUS_TRIAGE, size=label))
            for kind in score_cols
            for label, _ in windows
        )

    reported_cols = [
        VALUE_COL_FMT.format(kind=kind, agg=agg, size=label)
        for kind in score_cols
        for label, _ in windows
        for agg in reported_aggs
    ]
    return summarized.select([ID_COL, OFFSET_COL, LABEL_COL, *reported_cols]).sort(
        [ID_COL, OFFSET_COL]
    )
