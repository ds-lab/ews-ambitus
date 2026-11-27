"""Stage C data layer: read a Stage B run and shape it for the report.

Pure polars - no plotting import lives here, so the filtering and the summary table
stay testable on their own and `html.py` is the only module that needs bokeh.
"""
import json
from pathlib import Path

import polars as pl
import yaml

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.metrics import operating_points
from ews_eval.evaluation.triage import TRIAGE_AGG
from ews_eval.evaluation.windowing import AGGREGATIONS, EXPANDING_LABEL
from ews_eval.report.contrasts import load_contrasts

# The dimensions a curve can be pinned or split by. Everything else in a metrics row is
# either the x axis (offset_min), a metric, or provenance.
FACET_COLS = [
    "ews_model",
    "mask_id",
    "imputation_strategy",
    "gap_strategy",
    "score_kind",
    "aggregation",
    "window",
    "cohort",
]

# AUPRC leads and AUROC comes last, deliberately. At a prevalence near 0.0013 AUROC stays
# high for reasons unrelated to a score's usefulness, so it is kept as a curve - it is what
# the literature reports, and the only metric safe to compare across offsets - but the
# report defaults to METRIC_CHOICES[0] and nothing ranks by AUROC.
METRIC_CHOICES = (
    "auprc",
    "auprc_lift",
    "net_benefit_std",
    "pt_max",
    "pt_max_lift",
    "spec_at_fixed_sens",
    "sens_at_fixed_spec",
    "auroc",
)

# The metric the pipeline ranks by, wherever it names a "best" configuration.
RANK_METRIC = "auprc"

# The column names are the vocabulary of the pipeline, not of the person reading the plot.
DIM_LABELS = {
    "ews_model": "EWS",
    "mask_id": "Masking",
    "imputation_strategy": "Imputation",
    "gap_strategy": "Gap strategy",
    "score_kind": "Normalization",
    "aggregation": "Aggregation",
    "window": "Window",
    "cohort": "Cohort",
}

# The dropdown says what the metric is, not what its column is called.
METRIC_LABELS = {
    "auprc": "AUPRC",
    "auprc_lift": "AUPRC lift",
    "net_benefit_std": "Net benefit (standardised)",
    "pt_max": "Usefulness ceiling (p_t max)",
    "pt_max_lift": "Usefulness ceiling lift (p_t max / prevalence)",
    "spec_at_fixed_sens": "Specificity @ fixed Se",
    "sens_at_fixed_spec": "Sensitivity @ fixed Sp",
    "auroc": "AUROC",
}

# Per-point context carried alongside a metric, so a suspicious curve is explainable.
# `prevalence` doubles as the AUPRC no-skill baseline, which is why it rides along into
# every emitted table rather than only into the plot.
CONTEXT_COLS = [
    "n_cohort", "n", "coverage", "n_pos", "prevalence",
    "net_benefit", "net_benefit_all", "nb_threshold",
    "ppv_at_fixed_sens", "thresh_at_fixed_sens",
    "ppv_at_fixed_spec", "thresh_at_fixed_spec",
]

REQUIRED_COLS = [OFFSET_COL, *FACET_COLS, *METRIC_CHOICES, *CONTEXT_COLS]

# Columns a newer Stage B writes that an older `metrics.parquet` can be brought up to on
# read, because everything they are derived from is already in the file. 
BACKFILL_COLS = {
    # `pt_max` over the base rate it has to beat - see `metrics.pt_max_lift`.
    "pt_max_lift": (
        ("pt_max", "prevalence"),
        lambda: pl.when(pl.col("prevalence") > 0)
        .then(pl.col("pt_max") / pl.col("prevalence"))
        .otherwise(None),
    ),
}

# `parse_strategy` maps the config's "none" to None, so a baseline row carries a null.
NA = "none"

# Strategies are only meaningful where there is missingness to repair. `build_plan` skips
# them under the `full` mask, so a `full` row always carries the baseline - pinning a
# strategy must not make the `full` series disappear from a full-vs-none comparison.
MASK_WITHOUT_MISSINGNESS = "full"
EXEMPT_FROM_PIN = ("imputation_strategy", "gap_strategy")

# `metrics.cohorts()` name for "the patients still present at the largest offset".
REACHING_END_COHORT = "reaching_end"

# Dropdowns read better in a deliberate order than alphabetically.
_VALUE_ORDER: dict[str, tuple[str, ...]] = {
    "mask_id": ("full", "none"),
    "score_kind": ("raw", "norm"),
    "cohort": ("reaching_end", "reaching_t"),
    "aggregation": (*AGGREGATIONS, TRIAGE_AGG),
    "imputation_strategy": (NA,),
    "gap_strategy": (NA,),
    "window": (EXPANDING_LABEL,),
}


def backfill_derived(metrics: pl.DataFrame) -> pl.DataFrame:
    """Rebuild the `BACKFILL_COLS` this frame predates, where its inputs are present.

    Keeps a report over an older run working without a Stage B re-run. A column whose
    inputs are *also* missing is left alone, so `load_metrics` still refuses a file that
    is genuinely too old rather than papering over it.
    """
    have = set(metrics.columns)
    rebuilt = {
        name: expr()
        for name, (needs, expr) in BACKFILL_COLS.items()
        if name not in have and have.issuperset(needs)
    }
    return metrics.with_columns(**rebuilt) if rebuilt else metrics


def load_metrics(path: str | Path) -> pl.DataFrame:
    """Read a Stage B `metrics.parquet` and make its strategy columns groupable.

    The only normalisation needed: `imputation_strategy` and `gap_strategy` hold nulls
    rather than "none" for the baseline, and a null silently drops out of every
    `group_by` and every legend. Everything else is used as Stage B wrote it, bar the
    derived columns `backfill_derived` reconstructs for runs that predate them.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"No metrics at {path} - run Stage B for this config first.")

    metrics = backfill_derived(pl.read_parquet(path))
    missing = [col for col in REQUIRED_COLS if col not in metrics.columns]
    if missing:
        raise SystemExit(
            f"{path} is missing {missing} - it was written by an older Stage B. "
            f"Re-run stage_b_evaluate.py to regenerate it."
        )

    return metrics.with_columns(
        pl.col(col).fill_null(NA) for col in ("imputation_strategy", "gap_strategy")
    )


def load_run(run_dir: str | Path) -> tuple[pl.DataFrame, dict]:
    """The metrics of a run plus the context needed to label the report.

    The run directory is self-describing - Stage B copies both configs in next to the
    manifest - so nothing here has to reach back into the cache.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise SystemExit(f"{run_dir} is not a directory.")

    metrics = load_metrics(run_dir / "metrics.parquet")

    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    context = {
        # the directory leaf is a bare timestamp - the run names itself in the manifest
        "run": manifest.get("run", run_dir.name),
        "config": _read_yaml(run_dir / "config.yaml"),
        "eval_config": _read_yaml(run_dir / "eval_config.yaml"),
        "manifest": manifest,
        # None unless the eval config had an `evaluation.contrasts` block
        "contrasts": load_contrasts(run_dir),
    }
    return metrics, context


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def _sort_values(dim: str, values: list[str]) -> list[str]:
    """Known values first in their declared order, anything else appended sorted."""
    preferred = _VALUE_ORDER.get(dim, ())
    known = [v for v in preferred if v in values]
    return known + sorted(v for v in values if v not in known)


def dimension_values(metrics: pl.DataFrame) -> dict[str, list[str]]:
    """The dropdown contents: which values each dimension actually takes in this run."""
    return {
        dim: _sort_values(dim, metrics[dim].unique().drop_nulls().to_list())
        for dim in FACET_COLS
    }


def max_offset_table(metrics: pl.DataFrame) -> pl.DataFrame:
    """Performance over the whole trajectory: the last offset, expanding window.

    At the largest offset with no rolling window every aggregation has seen the entire
    mission, so this is the one slice that answers "how good is this score overall"
    rather than "how good is it this early".

    Only one cohort survives: `cohorts()` defines `reaching_end` as the patients still present at
    the largest offset, so at *that* offset it is `reaching_t` by construction - keeping
    both would print every row twice with identical numbers.
    """
    last_offset = metrics[OFFSET_COL].max()
    table = metrics.filter(
        (pl.col(OFFSET_COL) == last_offset)
        & (pl.col("window") == EXPANDING_LABEL)
        & (pl.col("cohort") == REACHING_END_COHORT)
    )
    if table.height == 0:
        raise SystemExit(
            f"No rows at offset {last_offset} with window '{EXPANDING_LABEL}' - the eval "
            f"config needs '{EXPANDING_LABEL}' in `evaluation.rolling_window_size`."
        )

    return (
        table.drop("cohort")
        .select([OFFSET_COL, *[c for c in FACET_COLS if c != "cohort"],
                 *CONTEXT_COLS, *METRIC_CHOICES])
        .sort(RANK_METRIC, descending=True, nulls_last=True)
    )


def no_skill_levels(eval_cfg: dict | None) -> dict[str, float | None]:
    """The no-skill level of each `METRIC_CHOICES` metric, keyed by column name.

    `None` means "not a constant": AUPRC's baseline is the prevalence, which drifts across
    offsets in the reaching_t cohort (0.00139 -> 0.00095 over the first hour of the full
    NEMSIS run), so a caller draws it as a curve rather than a flat reference line.
    """
    fixed_spec, fixed_sens, _ = operating_points(eval_cfg)
    return {
        "auprc": None,
        "auprc_lift": 1.0,
        # zero is "alert on nobody", the strategy always available for free
        "net_benefit_std": 0.0,
        # a score with no signal peaks at the base rate, so the ceiling's own no-skill
        # level is the prevalence - the same curve AUPRC uses
        "pt_max": None,
        "pt_max_lift": 1.0,
        "spec_at_fixed_sens": 1.0 - fixed_sens,
        "sens_at_fixed_spec": 1.0 - fixed_spec,
        "auroc": 0.5,
    }

