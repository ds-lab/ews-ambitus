"""Shaping every cohort loader ends with: outlier filter, regular time grid, patient bounds."""
import polars as pl

from ews_eval.data import io
from ews_eval.data.contract import CLOCK_COL, EWS_VITAL_COLS, ID_COL, VITAL_ALIASES


def filter_vitals_outliers(
    vitals_df: pl.DataFrame,
    outlier_limits: dict | None = None,
) -> pl.DataFrame:
    """Null out vitals outside the configured plausibility bounds.

    Args:
        vitals_df: cohort with the local column names (hr, rr, sbp, ...).
        outlier_limits: mapping from config-style parameter name (e.g. "heart_rate")
            to a [low, high] pair. Bounds for columns the cohort does not carry are
            ignored. Passing None leaves the DataFrame untouched.
    """
    if not outlier_limits:
        return vitals_df

    bounds = {
        VITAL_ALIASES.get(param, param): (low, high)
        for param, (low, high) in outlier_limits.items()
    }

    bounded = {col: pair for col, pair in bounds.items() if col in vitals_df.columns}
    filtered_df = vitals_df.with_columns(
        pl.when(pl.col(col).is_between(low, high)).then(pl.col(col)).otherwise(None).alias(col)
        for col, (low, high) in bounded.items()
    )

    # avoid silent failures: report how many values were nulled for each column
    for col in bounded:
        had = vitals_df.height - vitals_df[col].null_count()
        if not had:
            continue
        nulled = filtered_df[col].null_count() - vitals_df[col].null_count()
        share = nulled / had
        flag = "wrong unit?" if share > 0.5 else ""
        print(f"  outlier filter: {col:<8} {share:6.1%} nulled ({nulled:,} of {had:,}){flag}")

    return filtered_df


def grid_slot(grid_interval_min: int) -> pl.Expr:
    """The clock of the grid slot each reading falls into.

    The grid starts at each patient's first reading, and a slot is named by its end: slot L
    holds the readings in (L - interval, L]. So a row at clock L carries nothing recorded
    after L, and the first slot is the first reading alone - T minutes after it is exactly
    what was known by then. Truncating to the wall clock instead would let a slot see up to
    one interval ahead, by a different amount per patient.
    """
    t0 = pl.col(CLOCK_COL).min().over(ID_COL)
    slot = (
        ((pl.col(CLOCK_COL) - t0).dt.total_microseconds() / (grid_interval_min * 60_000_000))
        .ceil().cast(pl.Int64)
    )
    return (t0 + pl.duration(minutes=slot * grid_interval_min)).alias(CLOCK_COL)


def shape_kwargs(dataset_cfg: dict) -> dict:
    """The shaping knobs every loader reads out of the `dataset` block."""
    return {
        "grid_interval_min": dataset_cfg.get("grid_interval_min", 1),
        "minimum_timepoints": dataset_cfg.get("minimum_timepoints"),
        "minimum_duration_min": dataset_cfg.get("minimum_duration_min"),
        "maximum_duration_min": dataset_cfg.get("maximum_duration_min"),
        "outlier_limits": dataset_cfg.get("outlier_limits"),
    }


def shape_timeseries(
    df: pl.DataFrame,
    grid_interval_min: int = 1,
    minimum_timepoints: int | None = None,
    minimum_duration_min: int | None = None,
    maximum_duration_min: int | None = None,
    outlier_limits: dict | None = None,
) -> pl.DataFrame:
    """Shape an incoming cohort timeseries into the contract form: outlier filter, regular time grid, case length bounds.
    Identical for every dataset. Expects the contract naming already (`patient_id`, `clock` + one column per
    vital).
    
    Parameters:
        df: the cohort timeseries to shape.
        grid_interval_min: the time grid interval in minutes.
        minimum_timepoints: if given, drop patients with fewer than this many timepoints.
        minimum_duration_min: if given, drop patients whose first-to-last reading is shorter than this many minutes.
        maximum_duration_min: if given, drop patients whose first-to-last reading is longer than this many minutes.
        outlier_limits: if given, a mapping from parameter name to a [low, high] pair. Values outside the bounds are nulled.
        
    Returns:
        pl.DataFrame:   the shaped cohort timeseries, with one row per patient per timepoint, and the clock column upsampled to the requested interval. 
                        Patients not meeting the timepoint or duration criteria are dropped.
    """
    value_cols = [col for col in df.columns if col not in (ID_COL, CLOCK_COL)]

    # Per reading, before anything is aggregated, filter out outliers
    df = filter_vitals_outliers(df, outlier_limits)

    # A row without a vital some EWS scores (dbp, etCO2 or glucose alone, or nothing at
    # all) carries nothing a score can see: dropped here, it neither sets t0 or the end
    # nor counts as a timepoint. The upsample at the end puts the empty slot back if it
    # falls inside the trajectory.
    ews_cols = [col for col in EWS_VITAL_COLS if col in value_cols]
    if not ews_cols:
        raise ValueError(
            f"The cohort carries none of the vitals an EWS scores ({', '.join(EWS_VITAL_COLS)}); "
            f"it has {', '.join(value_cols)}."
        )
    df = df.filter(pl.any_horizontal(pl.col(ews_cols).is_not_null()))

    # A non-numeric vital (avpu) has no mean, so its slot takes the earliest reading that
    # carries one: `first()` alone takes the slot's first row, which may hold only other
    # vitals, and in file order - the raw exports are not sorted by time.
    grid = (
        df.sort([ID_COL, CLOCK_COL])
        .with_columns(grid_slot(grid_interval_min))
        .group_by([ID_COL, CLOCK_COL])
        .agg(
            [
                pl.col(col).mean() if df.schema[col].is_numeric() else pl.col(col).drop_nulls().first()
                for col in value_cols
            ]
        )
    )

    # The slot means stay unrounded (HR 90.5, 38.065 °C): earlywarn rounds every value
    # half-up to its ruleset's precision before scoring, imputed ones included, so a mean
    # between two closed ranges ([51, 90], [91, 110]) never scores as missing.

    bounds = []
    if minimum_timepoints is not None:
        bounds.append(pl.col("_timepoints") >= minimum_timepoints)
    if minimum_duration_min is not None:
        bounds.append(pl.col("_duration_min") >= minimum_duration_min)
    if maximum_duration_min is not None:
        bounds.append(pl.col("_duration_min") <= maximum_duration_min)

    if bounds:
        keep = (
            grid.group_by(ID_COL)
            .agg(
                pl.len().alias("_timepoints"),
                pl.col(CLOCK_COL)
                .max()
                .sub(pl.col(CLOCK_COL).min())
                .dt.total_minutes()
                .alias("_duration_min"),
            )
            .filter(pl.all_horizontal(bounds))
            .select(ID_COL)
        )
        grid = grid.join(keep, on=ID_COL, how="inner")
        io.log("after filtering patients on the grid", grid)

    # polars cannot upsample a frame without rows
    if grid.height == 0:
        return grid
    # upsample needs the frame sorted by clock within each patient - the join above
    # makes no promise about order.
    return grid.sort([ID_COL, CLOCK_COL]).upsample(
        time_column=CLOCK_COL,
        every=f"{grid_interval_min}m",
        group_by=ID_COL,
        maintain_order=True,
    )

