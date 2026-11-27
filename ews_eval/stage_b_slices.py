"""
Stage B-slices: the clinical metrics of Stage B, read per slice of the cohort.

Stage B asks how good a score is; this asks *for whom*. The same windows and the same
metrics engine, evaluated separately for encounters with little and with much missingness
per vital, per age band and per trajectory length - at one offset T, so a slice is a group
of patients rather than a curve over time.

The slices come from the unmasked cohort (evaluation/slicing.py) and are applied unchanged to
every arm, so within a slice two arms differ only in the score, never in the patients.
That is what makes the per-slice gain of a repair strategy over the unrepaired arm
readable - the question of the imputation branch.
"""
import argparse
import json
import shutil
from datetime import datetime

import polars as pl
import yaml

from ews_eval.cache import (
    CacheEntry,
    ParquetCache,
    covariate_payload,
    earlywarn_fingerprint,
)
from ews_eval.contract import OFFSET_COL
from ews_eval.data import load_covariates
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.metrics import (
    CI_COLS,
    METRIC_COLS,
    bootstrap_settings,
    get_metrics,
    min_positives,
    operating_points,
)
from ews_eval.evaluation.slicing import (
    ALL,
    SLICE_COLS,
    build_slice_table,
    print_slice_summary,
    slice_settings,
    slice_summary,
    slice_vars_for,
)
from ews_eval.evaluation.triage import triage_windows
from ews_eval.evaluation.windowing import (
    EXPANDING_LABEL,
    LATEST_MINUS_TRIAGE,
    parse_value_col,
    summarize_windows,
)
from ews_eval.stage_a_compute import (
    DEFAULT_CACHE_DIR,
    DEFAULT_RUNS_DIR,
    build_plan,
    make_run_dir,
    run_label,
)
from ews_eval.stage_b_evaluate import (
    EVAL_CONFIG_DIR,
    align,
    build_labels,
    label_entry,
    load_eval_cfg,
    resolve_score_cols,
    triage_gaps,
)

SLICE_METRICS = "slice_metrics.parquet"

# `get_metrics` can read every stratum twice - everyone present at T, and everyone present at
# the largest offset. With a single offset the two are the same patients; `reaching_end` is the
# one the bootstrap's `summary` scope attaches its intervals to, so it is the only one computed.
KEPT_COHORT = "reaching_end"

ARM_COLS = ["ews_model", "mask_id", "imputation_strategy", "gap_strategy", "scored_hash"]
SLICE_DTYPES = {
    "slice_var": pl.String, "slice_level": pl.String, "level_order": pl.Int32,
    "slice_lo": pl.Float64, "slice_hi": pl.Float64,
}
OUTPUT_COLS = [*ARM_COLS, *SLICE_COLS, *(c for c in METRIC_COLS if c != "cohort")]


def covariate_entry(
    dataset_cfg: dict, slices_cfg: dict, cache: ParquetCache, cohort_entry: CacheEntry
) -> CacheEntry:
    """Where the covariates of this cohort live in the cache."""
    return cache.entry(
        kind="covariates",
        name=f"covariates_{dataset_cfg.get('name', 'unknown')}",
        payload=covariate_payload(cohort_entry.digest, dataset_cfg, slices_cfg.get("covariates")),
    )


def point_eval_cfg(eval_cfg: dict, slices_cfg: dict) -> dict:
    """The eval config narrowed to the one offset, and to `slices.value_cols` if set.

    Narrowing the aggregations and windows before `summarize_windows` rather than
    selecting columns after it is what keeps a `value_cols` run cheap - the rolling
    expressions are the expensive part of Stage B. Without `value_cols` only the expanding
    window is kept: it is the one the slice report reads and the bootstrap brackets.
    """
    offset = slices_cfg["offset"]
    cfg = {**eval_cfg, "time_offsets_range": {"start": offset, "end": offset, "step": 1}}

    value_cols = slices_cfg["value_cols"]
    if not value_cols:
        cfg["rolling_window_size"] = [EXPANDING_LABEL]
    else:
        try:
            parsed = [parse_value_col(col) for col in value_cols]
        except ValueError as bad:
            raise SystemExit(f"`evaluation.slices.value_cols`: {bad}") from None
        cfg["aggregations"] = list(dict.fromkeys(p["aggregation"] for p in parsed))
        cfg["rolling_window_size"] = list(dict.fromkeys(p["window"] for p in parsed))
    return cfg


def triage_frame(
    frames: dict[tuple[str, str | None], pl.DataFrame],
    triage_cohort: pl.DataFrame,
    ews_model: str,
    gap: str | None,
    offset: int,
    normalize: bool,
) -> pl.DataFrame:
    """The triage baseline of `ews_model` under `gap` at the one offset, scored on first use
    and kept in `frames` - an arm's `latest-triage` and the baseline's own metrics share it."""
    if (ews_model, gap) not in frames:
        frames[(ews_model, gap)] = triage_windows(
            triage_cohort,
            ews_model,
            [offset],
            normalize=normalize,
            gap_strategy=gap,
        )
    return frames[(ews_model, gap)]


def metrics_at(windows_df: pl.DataFrame, eval_cfg: dict, keys: dict) -> pl.DataFrame:
    """`get_metrics` at the single offset, one cohort kept, `keys` added as columns."""
    metrics = get_metrics(windows_df, eval_cfg, cohort_names=(KEPT_COHORT,)).drop("cohort")
    return metrics.with_columns(
        pl.lit(value, dtype=SLICE_DTYPES.get(key, pl.String)).alias(key)
        for key, value in keys.items()
    )


def arm_slice_metrics(
    windows_df: pl.DataFrame, point_cfg: dict, arm: dict, wanted: list[str], members_by_var: dict
) -> pl.DataFrame:
    """One arm's metrics on the whole population and on every level of `wanted`."""
    frames = [metrics_at(windows_df, point_cfg, {
        **arm, "slice_var": ALL, "slice_level": ALL, "level_order": 0,
        "slice_lo": None, "slice_hi": None,
    })]
    for var in wanted:
        members = members_by_var[(var,)]
        joined = windows_df.join(members.select(ID_COL, "slice_level"), on=ID_COL, how="inner")
        by_level = joined.partition_by("slice_level", as_dict=True, include_key=False)
        for level in members.select(SLICE_COLS[1:]).unique().sort("level_order").iter_rows(named=True):
            sub = by_level.get((level["slice_level"],))
            if sub is None or sub.height == 0:
                continue
            frames.append(metrics_at(sub, point_cfg, {**arm, "slice_var": var, **level}))
    return pl.concat(frames, how="diagonal_relaxed")


def main():
    parser = argparse.ArgumentParser(description="Run the slice-based evaluation of ews_eval")
    parser.add_argument(
        "--yaml",
        type=str,
        required=True,
        help="Path to the experiment config file (the same one Stage A ran)"
    )
    parser.add_argument(
        "--eval",
        type=str,
        required=True,
        help=f"Path to the evaluation config, with an `evaluation.slices` block "
             f"(e.g. {EVAL_CONFIG_DIR}/icu_30min.yaml)"
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="The one offset T (min) to evaluate at - overrides `evaluation.slices.offset`"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help=f"Where Stage A put its parquets (default: {DEFAULT_CACHE_DIR})"
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=DEFAULT_RUNS_DIR,
        help=f"Where the run record is written (default: {DEFAULT_RUNS_DIR})"
    )
    parser.add_argument(
        "--refresh-labels",
        action="store_true",
        help="Re-fetch the labels even if they are cached"
    )
    parser.add_argument(
        "--refresh-covariates",
        action="store_true",
        help="Re-fetch the covariates (age, sex) even if they are cached"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report which arms are available, then exit"
    )
    parser.add_argument(
        "--earlywarn-fingerprint",
        choices=["commit", "version", "ignore"],
        default=None,
        help="Override cache.earlywarn_fingerprint from the config"
    )
    args = parser.parse_args()

    print(f"Load Config: {args.yaml} + {args.eval}")
    with open(args.yaml, "r") as f:
        cfg = yaml.safe_load(f)
    eval_cfg = load_eval_cfg(args.eval, cfg)
    label_cfg = eval_cfg["label"]
    slices_cfg = slice_settings(eval_cfg, offset=args.offset)
    offset = slices_cfg["offset"]

    boot = bootstrap_settings(eval_cfg)
    fixed_spec, fixed_sens, p_t = operating_points(eval_cfg)
    min_pos = min_positives(eval_cfg)
    triage = eval_cfg.get("triage_baseline", True)
    if not isinstance(triage, bool):
        raise SystemExit(f"`evaluation.triage_baseline` must be true or false, got {triage!r}.")

    cache_cfg = cfg.get("cache") or {}
    disabled = not cache_cfg.get("enabled", True)
    ew_mode = args.earlywarn_fingerprint or cache_cfg.get("earlywarn_fingerprint", "commit")
    earlywarn_fp = earlywarn_fingerprint(ew_mode)

    cache = ParquetCache(args.cache_dir)
    label_cache = ParquetCache(args.cache_dir, force=args.refresh_labels or disabled)
    covariate_cache = ParquetCache(args.cache_dir, force=args.refresh_covariates or disabled)

    cohort_entry, items = build_plan(cfg, cache, earlywarn_fp)
    labels_entry = label_entry(cfg["dataset"], label_cfg, label_cache, cohort_entry)

    # the arms to slice: the masks the slices block asks for, each with every strategy
    enabled = sorted({item.mask_cfg["id"] for item in items})
    unknown = [mask for mask in slices_cfg["mask_ids"] if mask not in enabled]
    if unknown:
        raise SystemExit(
            f"`evaluation.slices.mask_ids` names {unknown}, which {args.yaml} does not enable "
            f"(it has {enabled})."
        )
    selected = [item for item in items if item.mask_cfg["id"] in slices_cfg["mask_ids"]]
    available = [item for item in selected if item.scored_entry.path.exists()]
    missing = [item for item in selected if not item.scored_entry.path.exists()]

    print(f"Cache: {cache.root}")
    print(f"earlywarn ({ew_mode}): {earlywarn_fp or 'not fingerprinted'}")
    print(f"Cohort: {cohort_entry.path.name}")
    print(f"Label:  {label_cfg} -> {labels_entry.path.name}"
          f" ({'reuse' if labels_entry.hit else 'fetch'})")
    print(f"Offset: T={offset} min | masks {slices_cfg['mask_ids']} | "
          f"arms: {len(available)} scored, {len(missing)} missing")

    if not cohort_entry.path.exists():
        raise SystemExit(f"No cohort at {cohort_entry.path} - run Stage A for this config first.")
    for item in missing:
        print(f"  missing  {item.describe()}  ->  {item.scored_entry.path.name}")
    if not available:
        raise SystemExit("Nothing to evaluate - run Stage A for this config first.")
    if args.dry_run:
        for item in available:
            print(f"  ready    {item.describe()}  ->  {item.scored_entry.path.name}")
        return

    point_cfg = point_eval_cfg(eval_cfg, slices_cfg)
    print(f"Operating points: Se fixed at {fixed_sens:.0%}, Sp fixed at {fixed_spec:.0%} | "
          f"p_t={p_t:g} | min_positives {min_pos}")
    print("Bootstrap: " + (
        f"{boot['draws']} draws, scope {boot['scope']}, seed {boot['seed']}"
        if boot["enabled"] else "off (evaluation.bootstrap.enabled) - no intervals"
    ))

    # --- the slices: once for the run, from the unmasked cohort -------------------------
    labels_df, reused = labels_entry.get_or_compute(
        lambda: build_labels(cfg["dataset"], label_cfg, cohort_entry),
        context={"config": args.yaml, "eval_config": args.eval, "label": label_cfg},
    )
    label_positives = int(labels_df[LABEL_COL].sum())
    print(f"Labels {'reused' if reused else 'fetched'}: {labels_df.height:,} patients, "
          f"{label_positives:,} positive ({label_positives / max(labels_df.height, 1):.2%})")

    cohort_df = cohort_entry.read()
    print(f"Cohort read: {cohort_df.height:,} rows, {cohort_df[ID_COL].n_unique():,} patients")

    covariates_df, covariates_record = None, None
    if slices_cfg["age_bands"] or slices_cfg["sex"]:
        entry = covariate_entry(cfg["dataset"], slices_cfg, covariate_cache, cohort_entry)
        if cfg["dataset"].get("name") == "parquet" and not (slices_cfg["covariates"] or {}).get("path"):
            print("Covariates: none - a parquet dataset needs `evaluation.slices.covariates.path`")
        else:
            patient_ids = cohort_df[ID_COL].unique().to_list()
            covariates_df, reused = entry.get_or_compute(
                lambda: load_covariates(cfg["dataset"], slices_cfg["covariates"], patient_ids),
                context={"config": args.yaml, "eval_config": args.eval},
            )
            print(f"Covariates {'reused' if reused else 'fetched'}: {covariates_df.height:,} "
                  f"patients -> {entry.path.name}")
            covariates_record = {"hash": entry.digest, "path": str(entry.path)}

    rulesets = {item.ews_model: item.features for item in available}
    print(f"Slices at T={offset} min:")
    table = build_slice_table(cohort_df, labels_df, covariates_df, slices_cfg, rulesets)
    vitals = sorted({col for features in rulesets.values() for col in features} & set(cohort_df.columns))
    # `latest-triage` subtracts the triage baseline from every arm, so it needs the cohort too
    change = LATEST_MINUS_TRIAGE in point_cfg["aggregations"]
    triage_cohort = (align(cohort_df.select(ID_COL, CLOCK_COL, *vitals), labels_df)
                     if triage or change else None)
    # one triage frame per (EWS, gap strategy), shared by its arms and the baseline's own
    # metrics - at the one offset it is a row per patient
    triage_frames: dict[tuple[str, str | None], pl.DataFrame] = {}
    normalize = bool(cfg.get("normalize", False))
    del cohort_df

    population = table.select(ID_COL).unique()
    population_positives = int(
        population.join(labels_df, on=ID_COL, how="inner")[LABEL_COL].sum()
    )
    summary = slice_summary(table, labels_df, min_pos)
    print(f"  population: {population.height:,} labelled patients reaching T, "
          f"{population_positives:,} positive")
    print_slice_summary(summary)

    members_by_var = table.partition_by("slice_var", as_dict=True, include_key=False)
    slice_vars = [key[0] for key in members_by_var]

    # --- every arm, every slice --------------------------------------------------------
    all_metrics: list[pl.DataFrame] = []
    for item in available:
        print(f"Eval: {item.describe()}")

        score_cols = resolve_score_cols(item.ews_model, item.scored_entry)
        if slices_cfg["value_cols"]:
            # only the score kinds `value_cols` names are read and aggregated - point_eval_cfg
            # narrows the aggregations and windows the same way
            wanted_kinds = {parse_value_col(col)["score_kind"] for col in slices_cfg["value_cols"]}
            absent_kinds = sorted(wanted_kinds - set(score_cols))
            if absent_kinds:
                raise SystemExit(
                    f"`evaluation.slices.value_cols` asks for score kinds {absent_kinds}, which "
                    f"{item.describe()} does not produce (score kinds: {list(score_cols)})."
                )
            score_cols = {kind: col for kind, col in score_cols.items() if kind in wanted_kinds}

        scored_df = item.scored_entry.read(columns=[ID_COL, "clock", *score_cols.values()])
        aligned_df = align(scored_df, labels_df)
        if aligned_df.height == 0:
            print("  Skip: no patient has both a score and a label.")
            continue

        windows_df = summarize_windows(
            aligned_df,
            score_cols,
            point_cfg,
            triage_df=(
                triage_frame(
                    triage_frames,
                    triage_cohort,
                    item.ews_model,
                    item.gap_strategy,
                    offset,
                    normalize,
                )
                if change
                else None
            ),
        )
        if slices_cfg["value_cols"]:
            windows_df = windows_df.select(ID_COL, OFFSET_COL, LABEL_COL, *slices_cfg["value_cols"])

        # The slice population and the windows are cut by the same rule; a patient present
        # in one and not the other would silently fall out of every level.
        outside = windows_df.join(population, on=ID_COL, how="anti").height
        if outside:
            print(f"  warning: {outside:,} evaluated patients are in no slice")

        arm = {
            "ews_model": item.ews_model,
            "mask_id": item.mask_cfg["id"],
            "imputation_strategy": item.imputation_strategy,
            "gap_strategy": item.gap_strategy,
            "scored_hash": item.scored_entry.digest,
        }
        wanted = slice_vars_for(item.ews_model, item.features, slice_vars)
        arm_metrics = arm_slice_metrics(windows_df, point_cfg, arm, wanted, members_by_var)
        all_metrics.append(arm_metrics)

        whole = arm_metrics.filter(pl.col("slice_var") == ALL).drop_nulls("auprc_lift")
        headline = ""
        if whole.height:
            top = whole.sort("auprc_lift", descending=True).row(0, named=True)
            headline = (f" | whole population: best lift {top['auprc_lift']:.2f}x "
                        f"({top['value_col']}, {top['n']:,} patients, {top['n_pos']:,} positive)")
        print(f"  metrics: {arm_metrics.height:,} rows over {len(wanted)} slice variables"
              f"{headline}")

    # Triage baseline: the first value of each vital up to T, scored once - the same rows
    # Stage B adds, here per slice level. Once per gap strategy the sliced arms use, so an
    # arm can be read next to the triage scored with its own gap strategy.
    if triage and all_metrics:
        for ews_model in sorted(rulesets):
            features = rulesets[ews_model]
            for gap in triage_gaps(available, ews_model):
                print(f"Eval: {ews_model} | triage baseline | SCORE GAPS: {gap}")
                windows_df = triage_frame(
                    triage_frames,
                    triage_cohort,
                    ews_model,
                    gap,
                    offset,
                    normalize,
                )
                arm = {
                    "ews_model": ews_model, "mask_id": "none", "imputation_strategy": None,
                    "gap_strategy": gap, "scored_hash": "triage",
                }
                wanted = slice_vars_for(ews_model, features, slice_vars)
                all_metrics.append(arm_slice_metrics(windows_df, point_cfg, arm, wanted, members_by_var))
    del triage_cohort, triage_frames

    if not all_metrics:
        raise SystemExit("No metrics produced - every arm was skipped.")

    metrics = pl.concat(all_metrics, how="diagonal_relaxed")
    metrics = metrics.select(OUTPUT_COLS + [c for c in CI_COLS if c in metrics.columns])

    # Per-run record: both configs, the tidy metrics, and who was in which slice.
    run_dir = make_run_dir(args.runs_dir, args.yaml, "slices", args.eval)
    shutil.copyfile(args.yaml, run_dir / "config.yaml")
    shutil.copyfile(args.eval, run_dir / "eval_config.yaml")
    metrics.write_parquet(run_dir / SLICE_METRICS)
    summary.write_csv(run_dir / "slice_summary.csv")
    table.write_parquet(run_dir / "slice_membership.parquet")

    manifest = {
        "run": run_label(run_dir, args.runs_dir),
        "config": args.yaml,
        "eval_config": args.eval,
        "created": datetime.now().isoformat(timespec="seconds"),
        "cache_dir": str(cache.root),
        # the installed build; each combination below names the one that scored it
        "earlywarn": {"mode": ew_mode, **earlywarn_fingerprint("commit")},
        "cohort": {"hash": cohort_entry.digest, "path": str(cohort_entry.path)},
        "labels": {
            "hash": labels_entry.digest,
            "path": str(labels_entry.path),
            "patients": labels_df.height,
            "positive": label_positives,
        },
        "covariates": covariates_record,
        # resolved here, not just referenced, so a run stays self-describing
        "offset": offset,
        "slices": slices_cfg,
        "population": {"patients": population.height, "positive": population_positives},
        "slice_summary": summary.to_dicts(),
        "operating_points": {
            "fixed_sensitivity": fixed_sens,
            "fixed_specificity": fixed_spec,
            "threshold_probability": p_t,
        },
        "min_positives": min_pos,
        "triage_baseline": triage,
        "bootstrap": boot,
        "combinations": [
            {
                "ews_model": item.ews_model,
                "mask_id": item.mask_cfg["id"],
                "imputation_strategy": item.imputation_strategy,
                "gap_strategy": item.gap_strategy,
                "scored_hash": item.scored_entry.digest,
                # None: scored before Stage A recorded its earlywarn build
                "earlywarn": item.scored_entry.context().get("earlywarn"),
            }
            for item in available
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"\nSlice metrics: {run_dir / SLICE_METRICS} ({metrics.height:,} rows, "
          f"{metrics['value_col'].n_unique()} columns x {len(available)} arms)")


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
