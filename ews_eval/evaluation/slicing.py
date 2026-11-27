"""Who is in which slice: the per-patient strata the slice-based evaluation is cut by.

Every slice is a property of the *unmasked* cohort, computed once and applied to every
Stage A arm. A synthetic mask or an imputation strategy can change a patient's score, but
never the slice the patient is read in - otherwise "high missingness" would mean something
different in every arm and no two arms could be compared within a slice.

The slices are taken at one offset T, and so is the population: labelled patients whose
trajectory reaches T, which is exactly who `windowing.summarize_windows` keeps at that T.

    missing:<vital>              null share of the vital's grid slots in [t0, t0 + T], cut
                                 into quantile bins over the patients who have it at all,
                                 plus a `never` level for those who do not; a level's
                                 bounds are the number of values, not the share
    missing_per_occasion:<EWS>   share of the ruleset's vitals missing per occasion - a row
                                 with at least one of them - averaged over the occasions in
                                 [t0, t0 + T]; quantile bins plus `never` for a patient
                                 without a single occasion
    age                    banded at `age_bands`, `unknown` where the source has no age
    sex                    as the source records it, `unknown` where it records nothing
    trajectory_min         minutes of the whole cached trajectory, in quantile bins

The result is long: one row per (patient, slice variable), so one semi-join selects a
slice, whatever variable it belongs to.
"""
import polars as pl

from ews_eval.data.contract import (
    AGE_COL,
    CLOCK_COL,
    ID_COL,
    LABEL_COL,
    SEX_COL,
    VITAL_COLS,
    vital_columns,
)

ALL = "all"          # slice_var and slice_level of the whole population
NEVER = "never"      # a vital without a single observation in the window
UNKNOWN = "unknown"  # a covariate the source does not have for this patient

MISSING_PREFIX = "missing:"
OCCASION_PREFIX = "missing_per_occasion:"
AGE_VAR = "age"
SEX_VAR = "sex"
LENGTH_VAR = "trajectory_min"

# Source spelling (lowercased) -> the level name. Only the two spellings every source
# agrees on are renamed, so `female` means the same thing whichever dataset produced it;
# any other value the source records keeps its own spelling and becomes its own level.
SEX_LABELS = {"f": "female", "female": "female", "m": "male", "male": "male"}

SLICE_COLS = ["slice_var", "slice_level", "level_order", "slice_lo", "slice_hi"]

DEFAULT_SLICES: dict = {
    "offset": 60,
    "missingness": {"bins": 3},
    "age_bands": [18, 40, 65, 80],
    "sex": True,
    "trajectory_length": {"bins": 3},
    "mask_ids": ["none"],
    "value_cols": None,
    "covariates": None,
    "reference_levels": {},
}

EXAMPLE_BLOCK = """\
evaluation:
  slices:
    offset: 60                                 # the one T evaluated; --offset overrides it
    missingness: {bins: 3}                     # quantile bins per vital + per occasion over the ruleset
    age_bands: [18, 40, 65, 80]                # left-closed -> 18-39, 40-64, 65-79, 80+
    sex: true                                  # as recorded; false switches the slice off
    trajectory_length: {bins: 3}               # minutes of the whole cached trajectory
    mask_ids: ["none"]                         # add "mcar_10", ... for the decomposition
    value_cols: null                           # e.g. ["score_raw_max_none"]; null = every aggregation, window none
    reference_levels: {age: 65-79}             # what each group is compared with; default: its first level"""

# What a quantile bin is called, by how many bins survived the tie merge. A single bin
# only ever survives next to `never` (a lone level is skipped), so it reads as "has it".
_BIN_NAMES = {1: ("observed",), 2: ("low", "high"), 3: ("low", "mid", "high")}

_VALUE = "_v"
_COUNT_SUFFIX = "_values"  # missingness_shares: the number of values next to each share
_T0 = "_t0"
_T_END = "_t_end"


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
def _bins(value, key: str) -> dict | None:
    """A `{bins: n}` block, or None where the config switches the slice off."""
    if value in (None, False):
        return None
    block = {**DEFAULT_SLICES[key], **(value if isinstance(value, dict) else {})}
    bins = block.get("bins")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
        raise SystemExit(f"`evaluation.slices.{key}.bins` must be an integer >= 2, got {bins!r}.")
    return block


def reference_levels(slices_cfg: dict | None) -> dict[str, str]:
    """`slices.reference_levels`: slice variable -> the level its other levels are compared with.

    A variable left out is compared with its first level. Read by the report as well, from
    the run's copy of the eval config, so it is validated here once for both.
    """
    references = (slices_cfg or {}).get("reference_levels") or {}
    if not isinstance(references, dict) or not all(
        isinstance(variable, str) and isinstance(level, str)
        for variable, level in references.items()
    ):
        raise SystemExit(
            "`evaluation.slices.reference_levels` must map a slice variable to one of its "
            f"levels, both as text (e.g. {{age: 65-79, sex: male}}), got {references!r}."
        )
    return references


def slice_settings(eval_cfg: dict, offset: int | None = None) -> dict:
    """The `evaluation.slices` block, filled in from the defaults and validated.

    A slice family set to null (`age_bands: null`) is switched off. `offset` is the CLI
    override of `slices.offset` - an eval config is shared by datasets whose trajectories
    reach very different lengths, so the one T worth reading is a per-run choice.
    """
    block = (eval_cfg or {}).get("slices")
    if block is None:
        raise SystemExit(
            "The eval config has no `evaluation.slices` block - nothing says how to slice.\n"
            f"Add one, for example:\n\n{EXAMPLE_BLOCK}"
        )

    unknown = set(block) - set(DEFAULT_SLICES)
    if unknown:
        raise SystemExit(
            f"unknown keys in `evaluation.slices`: {sorted(unknown)} "
            f"(expected {sorted(DEFAULT_SLICES)})"
        )
    cfg = {**DEFAULT_SLICES, **block}
    if offset is not None:
        cfg["offset"] = offset

    if not isinstance(cfg["offset"], int) or isinstance(cfg["offset"], bool) or cfg["offset"] < 0:
        raise SystemExit(f"`evaluation.slices.offset` must be an integer >= 0, got {cfg['offset']!r}.")

    cfg["missingness"] = _bins(cfg["missingness"], "missingness")
    cfg["trajectory_length"] = _bins(cfg["trajectory_length"], "trajectory_length")

    bands = cfg["age_bands"]
    if bands is not None:
        if (not isinstance(bands, list) or not bands
                or not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bands)
                or any(a >= b for a, b in zip(bands, bands[1:]))):
            raise SystemExit(
                f"`evaluation.slices.age_bands` must be a non-empty, strictly increasing list "
                f"of numbers, got {bands!r}."
            )

    masks = cfg["mask_ids"]
    if not isinstance(masks, list) or not masks or not all(isinstance(m, str) for m in masks):
        raise SystemExit(f"`evaluation.slices.mask_ids` must be a non-empty list, got {masks!r}.")
    if "full" in masks:
        raise SystemExit(
            "`evaluation.slices.mask_ids` must not contain 'full': that arm keeps only patients "
            "complete on every ruleset vital, so its missingness is zero by construction and "
            "there is nothing to slice it by."
        )

    if cfg["sex"] is None:
        cfg["sex"] = False
    if not isinstance(cfg["sex"], bool):
        raise SystemExit(f"`evaluation.slices.sex` must be true or false, got {cfg['sex']!r}.")

    value_cols = cfg["value_cols"]
    if value_cols is not None and (
        not isinstance(value_cols, list) or not all(isinstance(c, str) for c in value_cols)
    ):
        raise SystemExit(f"`evaluation.slices.value_cols` must be a list or null, got {value_cols!r}.")

    cfg["reference_levels"] = reference_levels(cfg)

    if not any((cfg["missingness"], bands, cfg["sex"], cfg["trajectory_length"])):
        raise SystemExit("`evaluation.slices` switches every slice family off - nothing to cut.")
    return cfg


# --------------------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------------------
def _check_id_dtype(left: pl.DataFrame, right: pl.DataFrame, what: str) -> None:
    """A Float64/Int64 id mismatch joins to zero rows without ever raising."""
    if left.schema[ID_COL] != right.schema[ID_COL]:
        raise TypeError(
            f"{ID_COL} dtype mismatch: cohort is {left.schema[ID_COL]}, {what} are "
            f"{right.schema[ID_COL]}"
        )


def slice_population(cohort_df: pl.DataFrame, labels_df: pl.DataFrame, offset: int) -> pl.DataFrame:
    """Labelled patients whose trajectory reaches `offset`: id, t0, t_end, label.

    The same rule `summarize_windows` applies - a patient gets a window at T only while
    `t0 + T <= t_end` - so a slice partitions exactly the patients evaluated at T.
    """
    _check_id_dtype(cohort_df, labels_df, "labels")
    spans = cohort_df.group_by(ID_COL).agg(
        pl.col(CLOCK_COL).min().alias(_T0),
        pl.col(CLOCK_COL).max().alias(_T_END),
    )
    return (
        spans.join(labels_df.select(ID_COL, LABEL_COL), on=ID_COL, how="inner")
        .filter(pl.col(_T0) + pl.duration(minutes=offset) <= pl.col(_T_END))
    )


def missingness_shares(
    cohort_df: pl.DataFrame, population: pl.DataFrame, offset: int, vitals: list[str]
) -> pl.DataFrame:
    """Per patient and vital, the null share of the grid slots in [t0, t0 + offset].

    The cohort is on a regular grid (`shape_timeseries` upsamples it), so a row is a slot
    and the null share is the share of slots the vital was not measured in. Next to each
    share, `<vital>_values` counts the values - what a reader can picture ("2 values in
    30 minutes") where a share of 94% says little.
    """
    return (
        cohort_df.join(population.select(ID_COL, _T0), on=ID_COL, how="inner")
        .filter(pl.col(CLOCK_COL) <= pl.col(_T0) + pl.duration(minutes=offset))
        .group_by(ID_COL)
        .agg(
            *(pl.col(col).is_null().mean().alias(col) for col in vitals),
            # `count` counts the non-null values
            *(pl.col(col).count().alias(f"{col}{_COUNT_SUFFIX}") for col in vitals),
        )
    )


def _bounds_from(levels: pl.DataFrame, values: pl.DataFrame) -> pl.DataFrame:
    """`levels` with each level's bounds taken from `values` (id, _v) instead."""
    bounds = (
        levels.select(ID_COL, "slice_level")
        .join(values, on=ID_COL, how="inner")
        .group_by("slice_level")
        .agg(
            pl.col(_VALUE).min().cast(pl.Float64).alias("slice_lo"),
            pl.col(_VALUE).max().cast(pl.Float64).alias("slice_hi"),
        )
    )
    return (
        levels.drop("slice_lo", "slice_hi")
        .join(bounds, on="slice_level", how="left")
        .select(ID_COL, *SLICE_COLS)
    )


def occasion_missingness(
    cohort_df: pl.DataFrame,
    population: pl.DataFrame,
    offset: int,
    ruleset_vitals: dict[str, list[str]],
) -> pl.DataFrame:
    """Per patient and ruleset, the share of its vitals missing per occasion in [t0, t0 + offset].

    An occasion is a row with at least one of the ruleset's vitals - a time the patient was
    actually assessed. On a sparsely documented source most grid rows are slots the
    upsampling added, without any vital; averaging over the occasions only keeps how
    complete an assessment was apart from how often there was one. A patient without a
    single occasion gets 1.0, which `never_at=1.0` makes the `never` level.
    """
    shares = []
    for ews, vitals in ruleset_vitals.items():
        measured = pl.sum_horizontal(pl.col(vitals).is_not_null())  # vitals measured in the row
        # the mean over the occasions only; it is null without any, which counts as missing
        shares.append(
            (1 - measured / len(vitals))
            .filter(measured > 0)
            .mean()
            .fill_null(1.0)
            .alias(ews)
        )
    return (
        cohort_df.join(population.select(ID_COL, _T0), on=ID_COL, how="inner")
        .filter(pl.col(CLOCK_COL) <= pl.col(_T0) + pl.duration(minutes=offset))
        .group_by(ID_COL)
        .agg(shares)
    )


def _levels(frame: pl.DataFrame, var: str) -> pl.DataFrame:
    """`frame` (id, level, level_order, _v) -> the slice columns, bounds per level."""
    bounds = frame.group_by("slice_level").agg(
        pl.col(_VALUE).min().alias("slice_lo"),
        pl.col(_VALUE).max().alias("slice_hi"),
    )
    return (
        frame.join(bounds, on="slice_level", how="left")
        .select(
            ID_COL,
            pl.lit(var).alias("slice_var"),
            "slice_level",
            pl.col("level_order").cast(pl.Int32),
            pl.col("slice_lo").cast(pl.Float64),
            pl.col("slice_hi").cast(pl.Float64),
        )
    )


def quantile_levels(
    values: pl.DataFrame, var: str, bins: int, never_at: float | None = None
) -> pl.DataFrame:
    """Cut `values` (id, _v) into quantile bins; `_v >= never_at` becomes its own level.

    Bins are right-closed, (lo, hi], so a patient sitting exactly on an edge joins the
    lower bin. Ties are common here - on a 1-minute monitor grid most patients miss no
    heart rate at all - and a tie spanning an edge merges the two bins it separates
    rather than splitting identical patients; empty bins are dropped. The bins that are
    left are named low/(mid)/high when there are two or three, q1..qn otherwise.
    """
    values = values.drop_nulls(_VALUE)
    if never_at is None:
        never, observed = values.clear(), values
    else:
        never = values.filter(pl.col(_VALUE) >= never_at)
        observed = values.filter(pl.col(_VALUE) < never_at)

    parts = []
    n_observed_levels = 0
    if observed.height:
        series = observed[_VALUE]
        edges = sorted({
            float(series.quantile(k / bins, interpolation="linear")) for k in range(1, bins)
        })
        binned = observed.with_columns(
            pl.sum_horizontal([(pl.col(_VALUE) > edge).cast(pl.Int32) for edge in edges])
            .alias("_bin") if edges else pl.lit(0, dtype=pl.Int32).alias("_bin")
        )
        present = sorted(binned["_bin"].unique().to_list())
        n_observed_levels = len(present)
        names = _BIN_NAMES.get(len(present), tuple(f"q{i + 1}" for i in range(len(present))))
        rank = {b: i for i, b in enumerate(present)}
        parts.append(binned.with_columns(
            pl.col("_bin").replace_strict(rank).alias("level_order"),
            pl.col("_bin").replace_strict({b: names[i] for b, i in rank.items()})
            .alias("slice_level"),
        ).drop("_bin"))

    if never.height:
        parts.append(never.with_columns(
            pl.lit(n_observed_levels).alias("level_order"),
            pl.lit(NEVER).alias("slice_level"),
        ))

    if not parts:
        return pl.DataFrame(schema={ID_COL: values.schema[ID_COL], **_SLICE_SCHEMA})
    frame = pl.concat(
        [p.select(ID_COL, "slice_level", pl.col("level_order").cast(pl.Int32), _VALUE)
         for p in parts]
    )
    return _levels(frame, var)


def _band_names(edges: list[float]) -> list[str]:
    """`[18, 40, 65, 80]` -> `<18, 18-39, 40-64, 65-79, 80+`.

    Integer edges read the way clinicians write an age band, with the upper bound
    inclusive; anything else keeps the half-open interval visible.
    """
    if all(float(e).is_integer() for e in edges):
        ints = [int(e) for e in edges]
        middle = [f"{a}-{b - 1}" for a, b in zip(ints, ints[1:])]
        return [f"<{ints[0]}", *middle, f"{ints[-1]}+"]
    middle = [f"[{a:g},{b:g})" for a, b in zip(edges, edges[1:])]
    return [f"<{edges[0]:g}", *middle, f">={edges[-1]:g}"]


def band_levels(values: pl.DataFrame, var: str, edges: list[float]) -> pl.DataFrame:
    """Cut `values` (id, _v) at fixed, left-closed `edges`; a null becomes `unknown`."""
    names = _band_names(edges)
    band = pl.sum_horizontal([(pl.col(_VALUE) >= edge).cast(pl.Int32) for edge in edges])
    frame = values.with_columns(
        pl.when(pl.col(_VALUE).is_null()).then(pl.lit(len(names))).otherwise(band)
        .cast(pl.Int32).alias("level_order"),
    ).with_columns(
        pl.col("level_order").replace_strict(
            {i: name for i, name in enumerate([*names, UNKNOWN])}, return_dtype=pl.String
        ).alias("slice_level"),
    )
    return _levels(frame.select(ID_COL, "slice_level", "level_order", _VALUE), var)


def sex_levels(values: pl.DataFrame, var: str = SEX_VAR) -> pl.DataFrame:
    """Group `values` (id, _v) by the recorded sex; a null or blank becomes `unknown`.

    The one categorical slice variable, so it is built here rather than through `_levels`:
    that helper takes the min and max of `_v` per level and casts both to Float64, which a
    string has no answer for. A category spans no numeric range, so `slice_lo`/`slice_hi`
    are null - exactly what `band_levels` already writes for its `unknown` band, and what
    `report.slices.level_label` reads as "label this level by its name alone".

    `f`/`m` are renamed through `SEX_LABELS` so the level reads the same whichever source
    provided it. Any other recorded value keeps the source's own spelling and gets its own
    level - MC-MED's `U`, say - because folding it into `unknown` would erase the
    difference between "the source recorded unspecified" and "the source recorded nothing".
    Order is female, male, anything else alphabetically, then `unknown` last.
    """
    if not values.height:
        return pl.DataFrame(schema={ID_COL: values.schema[ID_COL], **_SLICE_SCHEMA})

    recorded = pl.col(_VALUE).cast(pl.String).str.strip_chars()
    frame = values.with_columns(
        pl.when(recorded.is_null() | (recorded.str.len_chars() == 0))
        .then(pl.lit(UNKNOWN))
        .otherwise(
            recorded.str.to_lowercase().replace_strict(SEX_LABELS, default=None)
            .fill_null(recorded)
        )
        .alias("slice_level")
    )

    present = set(frame["slice_level"].unique().to_list())
    named = [name for name in ("female", "male") if name in present]
    extras = sorted(present - {*named, UNKNOWN})
    ordered = [*named, *extras, *([UNKNOWN] if UNKNOWN in present else [])]
    rank = {name: i for i, name in enumerate(ordered)}

    return frame.select(
        ID_COL,
        pl.lit(var).alias("slice_var"),
        "slice_level",
        pl.col("slice_level").replace_strict(rank, return_dtype=pl.Int32).alias("level_order"),
        pl.lit(None, dtype=pl.Float64).alias("slice_lo"),
        pl.lit(None, dtype=pl.Float64).alias("slice_hi"),
    )


_SLICE_SCHEMA = {
    "slice_var": pl.String, "slice_level": pl.String, "level_order": pl.Int32,
    "slice_lo": pl.Float64, "slice_hi": pl.Float64,
}


# --------------------------------------------------------------------------------------
# the table
# --------------------------------------------------------------------------------------
def build_slice_table(
    cohort_df: pl.DataFrame,
    labels_df: pl.DataFrame,
    covariates_df: pl.DataFrame | None,
    slices_cfg: dict,
    rulesets: dict[str, list[str]],
) -> pl.DataFrame:
    """Every patient of the slice population, once per slice variable.

    Args:
        cohort_df: the unmasked cohort Stage A cached - never a masked or scored frame.
        labels_df: the endpoint's labels; unlabelled patients are not evaluated, so they
            take no part in the quantile edges either.
        covariates_df: `ews_eval.data.load_covariates`, or None for no covariates.
        slices_cfg: `slice_settings(eval_cfg)`.
        rulesets: EWS -> its required parameters, as contract columns. Only the vitals
            some ruleset reads are sliced by, and each ruleset gets its own share
            missing per occasion.

    Returns:
        long frame: `patient_id` + `SLICE_COLS`.
    """
    offset = slices_cfg["offset"]
    population = slice_population(cohort_df, labels_df, offset)
    if population.height == 0:
        raise SystemExit(f"No labelled patient's trajectory reaches T={offset} min - nothing to slice.")

    parts: list[pl.DataFrame] = []

    def add(frame: pl.DataFrame, var: str) -> None:
        """Keep a slice variable only if it actually separates the population."""
        levels = frame["slice_level"].unique().to_list()
        if len(levels) < 2:
            print(f"  skip {var}: a single level ({', '.join(levels) or 'none'}) "
                  f"- nothing to compare")
            return
        parts.append(frame)

    missing_cfg = slices_cfg["missingness"]
    if missing_cfg:
        used = {col for features in rulesets.values() for col in features}
        vitals = [col for col in vital_columns(cohort_df) if col in used]

        ruleset_vitals = {}
        for ews, features in rulesets.items():
            cols = [col for col in vitals if col in features]
            if cols:
                ruleset_vitals[ews] = cols
            else:
                print(f"  skip {OCCASION_PREFIX}{ews}: the cohort carries none of its vitals")
        if ruleset_vitals:
            per_occasion = occasion_missingness(cohort_df, population, offset, ruleset_vitals)
            for ews in ruleset_vitals:
                add(quantile_levels(
                    per_occasion.select(ID_COL, pl.col(ews).alias(_VALUE)),
                    f"{OCCASION_PREFIX}{ews}", missing_cfg["bins"], never_at=1.0,
                ), f"{OCCASION_PREFIX}{ews}")

        # binned by the share, but each level spans a number of values
        shares = missingness_shares(cohort_df, population, offset, vitals)
        for col in vitals:
            levels = quantile_levels(
                shares.select(ID_COL, pl.col(col).alias(_VALUE)),
                f"{MISSING_PREFIX}{col}", missing_cfg["bins"], never_at=1.0,
            )
            counts = shares.select(ID_COL, pl.col(f"{col}{_COUNT_SUFFIX}").alias(_VALUE))
            add(_bounds_from(levels, counts), f"{MISSING_PREFIX}{col}")

    if slices_cfg["age_bands"]:
        if covariates_df is None or AGE_COL not in covariates_df.columns:
            print(f"  skip {AGE_VAR}: the dataset provides no age")
        else:
            _check_id_dtype(cohort_df, covariates_df, "covariates")
            ages = population.select(ID_COL).join(
                covariates_df.select(ID_COL, pl.col(AGE_COL).alias(_VALUE)), on=ID_COL, how="left"
            )
            add(band_levels(ages, AGE_VAR, slices_cfg["age_bands"]), AGE_VAR)

    if slices_cfg["sex"]:
        if covariates_df is None or SEX_COL not in covariates_df.columns:
            print(f"  skip {SEX_VAR}: the dataset provides no sex")
        else:
            _check_id_dtype(cohort_df, covariates_df, "covariates")
            sexes = population.select(ID_COL).join(
                covariates_df.select(ID_COL, pl.col(SEX_COL).alias(_VALUE)), on=ID_COL, how="left"
            )
            add(sex_levels(sexes), SEX_VAR)

    length_cfg = slices_cfg["trajectory_length"]
    if length_cfg:
        lengths = population.select(
            ID_COL,
            (pl.col(_T_END) - pl.col(_T0)).dt.total_minutes().cast(pl.Float64).alias(_VALUE),
        )
        add(quantile_levels(lengths, LENGTH_VAR, length_cfg["bins"]), LENGTH_VAR)

    if not parts:
        raise SystemExit("No slice variable separates the population - nothing to evaluate.")
    return pl.concat(parts)


def slice_var_rank(var: str) -> tuple[int, str]:
    """Sort key of a slice variable: the reference, missing per occasion, the vitals, metadata."""
    if var == ALL:
        return (0, "")
    if var.startswith(OCCASION_PREFIX):
        return (1, var)
    if var.startswith(MISSING_PREFIX):
        name = var[len(MISSING_PREFIX):]
        return (2, f"{VITAL_COLS.index(name):02d}" if name in VITAL_COLS else name)
    return (3, {AGE_VAR: "0", SEX_VAR: "1", LENGTH_VAR: "2"}.get(var, var))


def slice_vars_for(ews_model: str, features: list[str], available: list[str]) -> list[str]:
    """The slice variables that say something about one ruleset.

    Slicing NEWS by the missingness of a vital NEWS never reads would only measure how
    that vital's missingness travels with the case mix; the share missing per occasion of
    another ruleset likewise. Age, sex and trajectory length apply to every ruleset.
    """
    wanted = {
        f"{OCCASION_PREFIX}{ews_model}",
        *(f"{MISSING_PREFIX}{col}" for col in features),
        AGE_VAR,
        SEX_VAR,
        LENGTH_VAR,
    }
    return sorted((var for var in available if var in wanted), key=slice_var_rank)


def slice_summary(table: pl.DataFrame, labels_df: pl.DataFrame, min_positives: int) -> pl.DataFrame:
    """Per slice level: patients, positives, prevalence and the value range it spans.

    The prevalence column is the first thing to read: it says whether a slice variable
    marks sicker or healthier patients, before any score is involved.
    """
    summary = (
        table.join(labels_df.select(ID_COL, LABEL_COL), on=ID_COL, how="inner")
        .group_by("slice_var", "slice_level", "level_order", "slice_lo", "slice_hi")
        .agg(
            pl.len().alias("patients"),
            pl.col(LABEL_COL).sum().cast(pl.Int64).alias("positives"),
        )
        .with_columns(
            (pl.col("positives") / pl.col("patients")).alias("prevalence"),
            (pl.col("positives") < min_positives).alias("below_min_positives"),
        )
    )
    order = sorted(summary["slice_var"].unique().to_list(), key=slice_var_rank)
    return summary.with_columns(
        pl.col("slice_var").replace_strict({v: i for i, v in enumerate(order)}).alias("_rank")
    ).sort("_rank", "level_order").drop("_rank")


def print_slice_summary(summary: pl.DataFrame) -> None:
    """The summary as the run log shows it."""
    print(f"    {'slice':<24} {'level':<9} {'range':>17} {'patients':>10} {'positives':>10}"
          f" {'prevalence':>11}")
    for row in summary.iter_rows(named=True):
        span = f"{row['slice_lo']:.3g}-{row['slice_hi']:.3g}" if row["slice_lo"] is not None else "-"
        flag = "  < min_positives" if row["below_min_positives"] else ""
        print(f"    {row['slice_var']:<24} {row['slice_level']:<9} {span:>17} "
              f"{row['patients']:>10,} {row['positives']:>10,} {row['prevalence']:>11.2%}{flag}")
