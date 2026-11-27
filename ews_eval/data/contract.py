"""The column contract every loader in ews_eval.data delivers and every ews_eval stage reads.

A loader turns one dataset's vocabulary into this; everything downstream of it -
outlier filter, masking, scoring, cache, metrics - only ever sees this. A foreign
dataset is usable the moment it meets the contract, see ews_eval/README.md.

    long format     one row per (patient_id, clock)
    patient_id      any dtype, but the *same* one as in that dataset's labels
    clock           Datetime on a regular grid - masking and imputation assume it,
                    data/timeseries.shape_timeseries produces it
    missing         null, never a sentinel code
    vitals          any numeric dtype (Int64, Float32, ... - nothing casts them)
    avpu            String: Alert | Voice | Pain | Unresponsive - the ruleset's words;
                    earlywarn reads 'Verbal' / 'Painful' as missing
    gcs             the summed total score, 3-15

Vital dtypes are not checked here.

Units are not encoded anywhere and cannot be checked, only assumed:

    temp     °C        sbp, dbp  mmHg          o2sat  %
    glucose  mg/dL     hr, rr    per minute    etco2  mmHg

Ruleset thresholds are fixed, so °F or mmol/L do not fail - EWS score wrong tho and
say nothing. The closest thing to a tripwire is `dataset.outlier_limits`, which
reports how much of each vital it nulled (data/timeseries.py).

Labels are a second, much smaller contract: one row per patient, `patient_id, label`,
label an integer 0/1.

Covariates are the third and smallest: one row per patient, `patient_id` plus whichever
per-patient metadata the loader can provide - today `age` in years and `sex` as the source
records it. They feed only the slice-based evaluation and never the cohort.
"""

import polars as pl

ID_COL = "patient_id"
CLOCK_COL = "clock"
LABEL_COL = "label"

# The vitals a cohort may carry
VITAL_COLS = ["sbp", "dbp", "hr", "o2sat", "rr", "etco2", "glucose", "avpu", "gcs", "temp"]

# The vitals some ruleset scores - every parameter of NEWS, MEWS, CEWS and qSOFA. Only a
# row carrying one of them starts a trajectory, ends it or counts as a timepoint
# (data/timeseries.shape_timeseries); dbp, etCO2 and glucose alone do not.
EWS_VITAL_COLS = ["sbp", "hr", "o2sat", "rr", "avpu", "gcs", "temp"]

# The covariates a covariate loader may provide. A numeric covariate is a number the
# slices band or bin; a categorical one is carried as the string the source records, so a
# slice level keeps the source's own vocabulary rather than an invented code.
AGE_COL = "age"
SEX_COL = "sex"
NUMERIC_COVARIATE_COLS = [AGE_COL]
CATEGORICAL_COVARIATE_COLS = [SEX_COL]

# An age past this is an entry error, not a patient (NEMSIS)
MAX_AGE_YEARS = 120.0

# earlywarn parameter name -> contract column name. `dataset.outlier_limits` is keyed the
# same way, and scoring hands this to earlywarn as its `aliases`.
VITAL_ALIASES = {
    "respiratory_rate": "rr",
    "oxygen_saturation": "o2sat",
    "systolic_bp": "sbp",
    "diastolic_bp": "dbp",
    "heart_rate": "hr",
    "temperature": "temp",
}


def vital_columns(df: pl.DataFrame) -> list[str]:
    """The contract vitals this cohort actually carries, in contract order.

    A loader only emits the vitals its source has (NEMSIS has no `temp`, MC-MED no `gcs`),
    so the columns to analyse are a property of the frame, not of the contract.
    """
    return [col for col in VITAL_COLS if col in df.columns]


def _check(df: pl.DataFrame, required: dict[str, pl.DataType | None], what: str) -> pl.DataFrame:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{what} violates the column contract: missing {missing}")

    wrong = {
        col: (df.schema[col], dtype)
        for col, dtype in required.items()
        if dtype is not None and df.schema[col] != dtype
    }
    if wrong:
        detail = ", ".join(f"{col}: {have} (expected {want})" for col, (have, want) in wrong.items())
        raise TypeError(f"{what} violates the column contract: {detail}")
    return df


def check_cohort(df: pl.DataFrame) -> pl.DataFrame:
    """Assert a loader returned a frame the rest of the pipeline can work on.

    Only the shape is checked - the columns and the clock dtype. The id dtype is left
    to the dataset (NEMSIS PcrKeys are Float64, other sources are strings): it only has
    to be the *same* dtype as in that dataset's labels, which is where the join happens
    and where it gets checked. 
    """
    return _check(df, {ID_COL: None, CLOCK_COL: pl.Datetime}, "cohort")


def check_labels(df: pl.DataFrame) -> pl.DataFrame:
    """Assert a label loader returned one binary label per patient."""
    _check(df, {ID_COL: None, LABEL_COL: None}, "labels")
    if not df.schema[LABEL_COL].is_integer():
        raise TypeError(f"labels violate the column contract: {LABEL_COL} is not an integer")
    # an unlabelled patient has no row at all - a null or a 2 is a loader bug, and every
    # metric downstream sums the label as a count of positives
    binary = df[LABEL_COL].is_in([0, 1]).fill_null(False)
    if not binary.all():
        bad = df.filter(~binary)[LABEL_COL]
        raise ValueError(
            f"labels violate the column contract: {LABEL_COL} is not binary, found {bad.unique().to_list()}"
        )
    if df[ID_COL].n_unique() != df.height:
        raise ValueError(f"labels violate the column contract: {ID_COL} is not unique")
    return df


def check_covariates(df: pl.DataFrame) -> pl.DataFrame:
    """Assert a covariate loader returned at most one row per patient."""
    _check(df, {ID_COL: None}, "covariates")
    if df[ID_COL].n_unique() != df.height:
        raise ValueError(f"covariates violate the column contract: {ID_COL} is not unique")
    return df
