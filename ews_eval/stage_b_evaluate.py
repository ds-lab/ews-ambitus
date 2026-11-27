"""
Stage B: evaluate the scores Stage A produced.
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml

from ews_eval.cache import CacheEntry, ParquetCache, earlywarn_fingerprint, label_payload
from ews_eval.contract import OFFSET_COL, score_col
from ews_eval.data import io, load_label
from ews_eval.data.contract import CLOCK_COL, EWS_VITAL_COLS, ID_COL, LABEL_COL
from ews_eval.evaluation.contrasts import (
    ArmStore,
    check_point_estimates,
    contrast_settings,
    expand_contrasts,
    missing_arms,
    point_estimates,
    run_contrasts,
)
from ews_eval.evaluation.metrics import (
    bootstrap_settings,
    get_metrics,
    min_positives,
    missing_score,
    operating_points,
)
from ews_eval.evaluation.slicing import slice_population
from ews_eval.evaluation.triage import triage_columns, triage_windows
from ews_eval.evaluation.windowing import (
    EXPANDING_LABEL,
    LATEST_MINUS_TRIAGE,
    VALUE_COL_FMT,
    summarize_windows,
    time_offsets,
)
from ews_eval.scoring.ews import required_parameters
from ews_eval.stage_a_compute import (
    DEFAULT_CACHE_DIR,
    DEFAULT_RUNS_DIR,
    build_plan,
    make_run_dir,
    run_label,
)

EVAL_CONFIG_DIR = Path(__file__).parent / "configs" / "eval"


def contrasts_file(eval_path: str | Path) -> Path | None:
    """The contrasts file an eval config points to (`evaluation.contrasts: <path>`), resolved
    against the eval config's folder - or None when it has no contrasts or holds them inline."""
    doc = yaml.safe_load(Path(eval_path).read_text()) or {}
    reference = (doc.get("evaluation") or {}).get("contrasts")
    return Path(eval_path).parent / reference if isinstance(reference, str) else None


def load_eval_cfg(eval_path: str | Path, run_cfg: dict | None = None) -> dict:
    """The `evaluation` block of an eval config, with a referenced contrasts file read in.

    The contrasts live in their own file so every endpoint of one kind of run shares one
    pre-specified list; to everything downstream they look as if written inline.

    A `min_positives` in the experiment config `run_cfg` replaces the eval config's: a dev
    sample holds too few positives for the gate a full run needs.
    """
    doc = yaml.safe_load(Path(eval_path).read_text()) or {}
    eval_cfg = doc.get("evaluation")
    if not eval_cfg or not eval_cfg.get("label"):
        raise SystemExit(f"{eval_path} has no `evaluation.label` block - nothing to evaluate against.")
    path = contrasts_file(eval_path)
    if path is not None:
        if not path.exists():
            raise SystemExit(f"{eval_path}: `evaluation.contrasts` points to {path}, which does not exist.")
        eval_cfg["contrasts"] = yaml.safe_load(path.read_text())
    if run_cfg and "min_positives" in run_cfg:
        eval_cfg["min_positives"] = run_cfg["min_positives"]
    return eval_cfg


def label_entry(
    dataset_cfg: dict, label_cfg: dict, cache: ParquetCache, cohort_entry: CacheEntry
) -> CacheEntry:
    """Where the labels for this (cohort, endpoint) pair live in the cache."""
    return cache.entry(
        kind="labels",
        name=f"label_{label_cfg.get('type', 'unknown')}",
        payload=label_payload(cohort_entry.digest, dataset_cfg, label_cfg),
    )


def build_labels(dataset_cfg: dict, label_cfg: dict, cohort_entry: CacheEntry) -> pl.DataFrame:
    """Fetch the ground truth for the patients that are in the cohort.

    Restricting to the cohort ids is what keeps the fetch small; the label loader
    applies its own eligibility filters on top (transported to hospital, parseable
    timestamps, ...), so the result is a *subset* - patients it drops are patients
    the endpoint was never defined for, and the aligner has to drop them too.
    """
    patient_ids = (
        pl.read_parquet(cohort_entry.path, columns=[ID_COL])[ID_COL].unique().to_list()
    )
    print(f"Labels: fetching for {len(patient_ids):,} cohort patients")
    return load_label(dataset_cfg, label_cfg, patient_ids)


def restrict_to_observed_slots(
    cohort_df: pl.DataFrame, labels_df: pl.DataFrame, t_max: int, minimum: int
) -> pl.DataFrame:
    """The labels of the patients with at least `minimum` grid slots in [t0, t0 + t_max] that
    hold an EWS vital - a slot with only a vital no EWS scores (e.g. diastolic pressure)
    counts as empty, as it does for t0.

    Restricting the labels restricts everything downstream - every arm, the triage baseline
    and the contrasts are aligned to them - so all arms still see the same patients.
    """
    vitals = [col for col in EWS_VITAL_COLS if col in cohort_df.columns]
    t0 = pl.col(CLOCK_COL).min().over(ID_COL)
    kept = (
        cohort_df.filter(pl.col(CLOCK_COL) <= t0 + pl.duration(minutes=t_max))
        .group_by(ID_COL)
        .agg(observed_slots=pl.any_horizontal(pl.col(vitals).is_not_null()).sum())
        .filter(pl.col("observed_slots") >= minimum)
    )
    return labels_df.join(kept.select(ID_COL), on=ID_COL, how="semi")


def evaluation_flow(
    cohort_df: pl.DataFrame,
    labels_df: pl.DataFrame,
    t_max: int,
    minimum_slots: int | None = None,
) -> pl.DataFrame:
    """The last steps of the flow diagram: the cohort, its labelled patients, and those of them
    whose trajectory reaches `t_max` - the `reaching_end` cohort of the metrics. With
    `minimum_slots`, a last step keeps those of them with that many measured slots up to
    `t_max` (the cohort then needs its EWS vital columns).

    Counted on the unmasked cohort (`ID_COL`, `CLOCK_COL` are enough), with the rule of
    `summarize_windows` via `slice_population`.
    """
    # every trajectory reaches its own start, so offset 0 is the cohort's labelled patients
    labelled = slice_population(cohort_df, labels_df, 0)
    reaching_end = slice_population(cohort_df, labels_df, t_max)
    steps = [
        ("cohort", cohort_df[ID_COL].n_unique(), None),
        ("labelled", labelled.height, int(labelled[LABEL_COL].sum())),
        (
            f"reaching_end (T_max = {t_max})",
            reaching_end.height,
            int(reaching_end[LABEL_COL].sum()),
        ),
    ]
    if minimum_slots is not None:
        kept = restrict_to_observed_slots(cohort_df, reaching_end, t_max, minimum_slots)
        steps.append(
            (
                f">= {minimum_slots} observed slots up to T_max",
                kept.height,
                int(kept[LABEL_COL].sum()),
            )
        )
    return pl.DataFrame(
        steps,
        schema={
            "step": pl.String,
            "patients": pl.Int64,
            "positives": pl.Int64,
        },
        orient="row",
    )

def resolve_score_cols(ews_model: str, scored_entry: CacheEntry) -> dict[str, str]:
    """The score columns to evaluate: the raw one, and the normalized one if it exists.

    Both are carried through - normalized makes rulesets with different scales
    comparable, raw stays clinically readable - so the metrics step can pick per
    metric. A run with `normalize: false` simply has no normalized column.
    """
    candidates = {
        "raw": score_col(ews_model),
        "norm": score_col(ews_model, normalized=True),
    }
    available = pl.scan_parquet(scored_entry.path).collect_schema().names()
    resolved = {kind: col for kind, col in candidates.items() if col in available}

    if "raw" not in resolved:
        raise SystemExit(
            f"{scored_entry.path.name} has no column {candidates['raw']!r} - "
            f"it holds {available}."
        )
    return resolved


def align(scored_df: pl.DataFrame, labels_df: pl.DataFrame) -> pl.DataFrame:
    """The first step of the metrics engine: put score and ground truth side by side.

    Inner join on purpose - a patient without a label cannot be scored against, and
    a label without scores has nothing to score. Both are dropped silently here and
    reported by the caller.
    """
    score_dtype, label_dtype = scored_df.schema[ID_COL], labels_df.schema[ID_COL]
    if score_dtype != label_dtype:
        # a Float64/Int64 mismatch joins to zero rows without ever raising
        raise TypeError(
            f"{ID_COL} dtype mismatch: scores are {score_dtype}, labels are {label_dtype}"
        )

    return scored_df.join(labels_df, on=ID_COL, how="inner")


def triage_gaps(available: list, ews_model: str) -> list[str | None]:
    """The gap strategies the triage baseline of `ews_model` is scored with: every one the
    run's combinations use, plus none at all - unscored gaps first."""
    gaps = {item.gap_strategy for item in available if item.ews_model == ews_model}
    return sorted(gaps | {None}, key=lambda gap: (gap is not None, gap or ""))


def arms_by_triage(available: list) -> dict[tuple[str, str | None], list]:
    """Every triage baseline the run scores - (EWS, gap strategy), EWS by name and the gap
    strategies as `triage_gaps` orders them - with the arms scored by that EWS and gap
    strategy. Those are the arms whose `latest-triage` subtracts this baseline. A baseline
    no arm shares (the unscored gaps, when every arm scores them) keeps an empty list."""
    groups: dict[tuple[str, str | None], list] = {}
    for ews_model in sorted({item.ews_model for item in available}):
        for gap in triage_gaps(available, ews_model):
            groups[(ews_model, gap)] = [
                item
                for item in available
                if item.ews_model == ews_model and item.gap_strategy == gap
            ]
    return groups


def contrast_columns(available: list, eval_cfg: dict, triage: bool, normalize: bool) -> dict[tuple, set[str]]:
    """The names of the columns that will be produced by each combination of the available items, for the purpose of 
    checking that the contrasts requested in the config are actually available.
    
    Example columns result:
    columns = {
        ("NEWS", "none", "forward", None): {"score_raw_max_none", "score_raw_mean_none"},
        ("NEWS", "none", None, None):      {"score_raw_max_none", "score_raw_mean_none", "score_raw_triage_none"},
    }
    """
    aggregations = list(eval_cfg.get("aggregations") or [])
    windows = list(eval_cfg.get("rolling_window_size") or [EXPANDING_LABEL])
    columns: dict[tuple, set[str]] = {}
    for item in available:
        kinds = resolve_score_cols(item.ews_model, item.scored_entry)
        key = (item.ews_model, item.mask_cfg["id"], item.imputation_strategy, item.gap_strategy)
        columns.setdefault(key, set()).update(
            VALUE_COL_FMT.format(kind=kind, agg=agg, size=window)
            for kind in kinds for agg in aggregations for window in windows
        )
    if triage:
        for ews_model in {item.ews_model for item in available}:
            for gap in triage_gaps(available, ews_model):
                columns.setdefault((ews_model, "none", None, gap), set()).update(
                    triage_columns(normalize).values()
                )
    return columns


def main():
    parser = argparse.ArgumentParser(description="Run Stage B of ews_eval")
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
        help=f"Path to the evaluation config defining the endpoint (e.g. {EVAL_CONFIG_DIR}/mortality_48h_30min.yaml)"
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
        help=f"Where the metrics of a run are written (default: {DEFAULT_RUNS_DIR})"
    )
    parser.add_argument(
        "--refresh-labels",
        action="store_true",
        help="Re-fetch the labels even if they are cached"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report which combinations are available, then exit"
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

    boot = bootstrap_settings(eval_cfg)
    fixed_spec, fixed_sens, p_t = operating_points(eval_cfg)
    missing_mode = missing_score(eval_cfg)
    triage = eval_cfg.get("triage_baseline", True)
    if not isinstance(triage, bool):
        raise SystemExit(f"`evaluation.triage_baseline` must be true or false, got {triage!r}.")
    # the sensitivity rule; None (the primary analysis) keeps everyone
    min_slots = eval_cfg.get("minimum_observed_slots")

    cache_cfg = cfg.get("cache") or {}
    ew_mode = args.earlywarn_fingerprint or cache_cfg.get("earlywarn_fingerprint", "commit")
    earlywarn_fp = earlywarn_fingerprint(ew_mode)
    
    cache = ParquetCache(args.cache_dir)
    label_cache = ParquetCache(
        args.cache_dir,
        force=args.refresh_labels or not cache_cfg.get("enabled", True),
    )

    cohort_entry, items = build_plan(cfg, cache, earlywarn_fp)
    labels_entry = label_entry(cfg["dataset"], label_cfg, label_cache, cohort_entry)

    print(f"Cache: {cache.root}")
    print(f"earlywarn ({ew_mode}): {earlywarn_fp or 'not fingerprinted'}")

    if not cohort_entry.path.exists():
        raise SystemExit(f"No cohort at {cohort_entry.path} - run Stage A for this config first.")

    available = [item for item in items if item.scored_entry.path.exists()]
    missing = [item for item in items if not item.scored_entry.path.exists()]

    print(f"Cohort: {cohort_entry.path.name}")
    print(f"Label:  {label_cfg} -> {labels_entry.path.name}"
          f" ({'reuse' if labels_entry.hit else 'fetch'})")
    print(f"Combinations: {len(available)} scored, {len(missing)} missing")

    for item in missing:
        print(f"  missing  {item.describe()}  ->  {item.scored_entry.path.name}")
    if not available:
        raise SystemExit("Nothing to evaluate - run Stage A for this config first.")

    # Pre-specified contrasts: resolved against the run before anything is computed
    contrast_cfg = contrast_settings(eval_cfg)
    contrasts, arm_store = [], None
    if contrast_cfg:
        contrasts = expand_contrasts(
            contrast_cfg, sorted({item.ews_model for item in available}), time_offsets(eval_cfg)
        )
        absent = missing_arms(
            contrasts,
            contrast_columns(available, eval_cfg, triage, bool(cfg.get("normalize", False))),
        )
        if absent:
            raise SystemExit(
                "`evaluation.contrasts` names arms this run does not produce:\n  "
                + "\n  ".join(arm.label for arm in absent)
            )
        arm_store = ArmStore(contrasts)
        print(f"Contrasts: {len(contrasts)} tests, "
              f"{len(arm_store.arms)} arms, {contrast_cfg['draws']} draws")
    if args.dry_run:
        for item in available:
            print(f"  ready    {item.describe()}  ->  {item.scored_entry.path.name}")
        return

    # Once for the whole run: every combination scores a subset of the same cohort, so the same ground truth serves all of them 
    label_state: dict = {}

    def fetch_labels() -> pl.DataFrame:
        io.steps.clear()
        labels = build_labels(cfg["dataset"], label_cfg, cohort_entry)
        label_state["flow"] = pl.DataFrame(io.steps)
        return labels

    labels_df, reused = labels_entry.get_or_compute(
        fetch_labels,
        context={"config": args.yaml, "eval_config": args.eval, "label": label_cfg},
    )
    label_positives = int(labels_df[LABEL_COL].sum())
    print(f"Labels {'reused' if reused else 'fetched'}: {labels_df.height:,} patients, "
          f"{label_positives:,} positive ({label_positives / max(labels_df.height, 1):.2%})")

    offsets = time_offsets(eval_cfg)
    # the flow counts from every labelled patient, also when the sensitivity rule below drops some
    flow_labels_df = labels_df
    cohort_cols = cohort_entry.columns()
    vital_cols = [col for col in EWS_VITAL_COLS if col in cohort_cols]
    if min_slots is not None:
        labels_df = restrict_to_observed_slots(
            cohort_entry.read(columns=[ID_COL, CLOCK_COL, *vital_cols]),
            labels_df,
            offsets[-1],
            min_slots,
        )
        kept_positives = int(labels_df[LABEL_COL].sum())
        print(f"Minimum observed slots: {min_slots} up to T_max = {offsets[-1]} -> "
              f"{labels_df.height:,} patients, {kept_positives:,} positive")
    print(f"Offsets: {offsets[0]}..{offsets[-1]} min in {len(offsets)} steps | "
          f"window sizes {eval_cfg.get('rolling_window_size', ['none'])}) | "
          f"aggregations: {eval_cfg['aggregations']}")
    print(f"Operating points: Se fixed at {fixed_sens:.0%}, Sp fixed at {fixed_spec:.0%} | "
          f"decision threshold p_t={p_t:g} (1 case = {(1 - p_t) / p_t:.0f} false alarms)")
    print("Bootstrap: " + (
        f"{boot['draws']} draws, scope {boot['scope']}, seed {boot['seed']}"
        if boot["enabled"] else "off (evaluation.bootstrap.enabled)"
    ))
    print(f"Missing score: {missing_mode} | triage baseline: {'on' if triage else 'off'}")

    all_metrics: list[pl.DataFrame] = [] # collect all results
    triage_metrics: list[pl.DataFrame] = []

    change = LATEST_MINUS_TRIAGE in eval_cfg["aggregations"]
    aligned_cohort = None
    if triage or change:
        params = sorted({p for item in available for p in required_parameters(item.ews_model)})
        cohort_df = cohort_entry.read(
            columns=[ID_COL, CLOCK_COL, *[p for p in params if p in cohort_cols]]
        )
        aligned_cohort = align(cohort_df, labels_df)
        del cohort_df

    for (ews_model, gap), group in arms_by_triage(available).items():
        triage_df = None
        if aligned_cohort is not None:
            triage_df = triage_windows(
                aligned_cohort, ews_model, offsets,
                normalize=bool(cfg.get("normalize", False)), gap_strategy=gap,
            )

        for item in group:
            print(f"Eval: {item.describe()}")

            # only the id, the clock and the EWS (total and normalized if available)
            score_cols = resolve_score_cols(item.ews_model, item.scored_entry)
            scored_df = item.scored_entry.read(columns=[ID_COL, CLOCK_COL, *score_cols.values()])
            aligned_df = align(scored_df, labels_df)

            scored_patients = scored_df[ID_COL].n_unique()
            aligned_patients = aligned_df[ID_COL].n_unique()
            print(f"  scored : {scored_df.height:,} rows, {scored_patients:,} patients, "
                  f"scores: {list(score_cols.values())}")
            print(f"  aligned: {aligned_df.height:,} rows, {aligned_patients:,} patients "
                  f"({scored_patients - aligned_patients:,} unlabelled dropped)")

            if aligned_df.height == 0:
                print("  Skip: no patient has both a score and a label.")
                continue

            # one row per patient - the label is constant within a trajectory
            positives = int(aligned_df.unique(subset=[ID_COL])[LABEL_COL].sum())
            print(f"  labels : {positives:,} of {aligned_patients:,} patients positive "
                  f"({positives / aligned_patients:.2%})")

            windows_df = summarize_windows(aligned_df, score_cols, eval_cfg, triage_df=triage_df)
            if arm_store is not None:
                combination = (item.ews_model, item.mask_cfg["id"], item.imputation_strategy, item.gap_strategy)
                arm_store.add(windows_df, arm_store.arms_for(combination, triage=False))

            value_cols = [c for c in windows_df.columns if c not in (ID_COL, OFFSET_COL, LABEL_COL)]

            empty = int(
                windows_df.select(pl.all_horizontal(pl.col(value_cols).is_null()).sum()).item()
            )
            print(f"  windows: {windows_df.height:,} (patient, offset) rows, "
                  f"{windows_df[OFFSET_COL].n_unique()} offsets covered, {empty:,} without any score")

            metrics_df = get_metrics(windows_df, eval_cfg).with_columns(
                pl.lit(item.ews_model, dtype=pl.String).alias("ews_model"),
                pl.lit(item.mask_cfg["id"], dtype=pl.String).alias("mask_id"),
                pl.lit(item.imputation_strategy, dtype=pl.String).alias("imputation_strategy"),
                pl.lit(item.gap_strategy, dtype=pl.String).alias("gap_strategy"),
                pl.lit(item.scored_entry.digest, dtype=pl.String).alias("scored_hash"),
            )
            all_metrics.append(metrics_df)

            best = (
                metrics_df.filter(pl.col("cohort") == "reaching_end")
                .drop_nulls("auprc")
                .sort("auprc", descending=True)
            )
            if best.height:
                top = best.row(0, named=True)
                print(f"  metrics: {metrics_df.height} rows | best AUPRC {top['auprc']:.5f} "
                      f"({top['auprc_lift']:.1f}x baseline {top['prevalence']:.5f}) "
                      f"({top['value_col']} @ T={top[OFFSET_COL]})")
            else:
                print(f"  metrics: {metrics_df.height} rows | no evaluable stratum")

        if triage:
            print(f"Eval: {ews_model} | triage baseline (first value per vital up to T) | "
                  f"SCORE GAPS: {gap}")
            if arm_store is not None:
                arm_store.add(triage_df, arm_store.arms_for((ews_model, "none", None, gap), triage=True))
            triage_metrics.append(get_metrics(triage_df, eval_cfg).with_columns(
                pl.lit(ews_model, dtype=pl.String).alias("ews_model"),
                pl.lit("none", dtype=pl.String).alias("mask_id"),
                pl.lit(None, dtype=pl.String).alias("imputation_strategy"),
                pl.lit(gap, dtype=pl.String).alias("gap_strategy"),
                pl.lit("triage", dtype=pl.String).alias("scored_hash"),
            ))
        del triage_df
    del aligned_cohort

    if not all_metrics:
        raise SystemExit("No metrics produced - every combination was skipped.")

    metrics = pl.concat(all_metrics + triage_metrics)

    # Every combination - and the triage baseline - must be evaluated on the same patients:
    # masking, imputation and gap strategies blank values but never drop rows, and a missing
    # score counts instead of being dropped. Only the `full` mask arm differs by design.
    drift = (
        metrics.filter(pl.col("mask_id") != "full")
        .group_by("cohort", OFFSET_COL)
        .agg(pl.col("n_cohort").n_unique().alias("sizes"), pl.col("n_cohort").unique().alias("n_cohort"))
        .filter(pl.col("sizes") > 1)
    )
    if drift.height:
        print(f"\nWARNING: the patients differ between combinations at {drift.height} "
              f"(cohort, offset) strata - their metrics are not comparable:")
        print(drift.sort("cohort", OFFSET_COL))
    else:
        print("\nSame patients in every combination (mask `full` aside) at every offset.")

    # The flow diagram's last steps, on the unmasked cohort - independent of the arms
    flow = evaluation_flow(
        cohort_entry.read(
            columns=[ID_COL, CLOCK_COL, *(vital_cols if min_slots is not None else [])]
        ),
        flow_labels_df,
        offsets[-1],
        min_slots,
    )

    # Per-run record: both configs plus the tidy metrics, ready to plot.
    run_dir = make_run_dir(args.runs_dir, args.yaml, "pred_util", args.eval)
    shutil.copyfile(args.yaml, run_dir / "config.yaml")
    shutil.copyfile(args.eval, run_dir / "eval_config.yaml")
    # the eval config only names the contrasts file - keep the file, so the run describes itself
    contrasts_path = contrasts_file(args.eval)
    if contrasts_path is not None:
        shutil.copyfile(contrasts_path, run_dir / "contrasts.yaml")
    metrics.write_parquet(run_dir / "metrics.parquet")
    if "flow" not in label_state:
        print("Labels came from the cache - the manifest gets no label_flow "
              "(--refresh-labels re-fetches them).")

    # Written after the metrics, so a failing check below still leaves them on disk
    if contrast_cfg:
        # the undrawn values first: a mismatch shows in minutes, before hours of draws
        estimates = point_estimates(arm_store, contrasts, contrast_cfg, eval_cfg)
        checked = check_point_estimates(contrasts, estimates, metrics)
        print(f"\nContrasts: point estimates - {checked:,} arm values match Stage B's metrics")
        print(f"Contrasts: paired bootstrap, {contrast_cfg['draws']} draws per pair and offset")
        contrasts_df = run_contrasts(arm_store, contrasts, contrast_cfg, eval_cfg)
        contrasts_df.write_parquet(run_dir / "contrasts.parquet")
        with pl.Config(tbl_width_chars=200, fmt_str_lengths=40, float_precision=4):
            print(
                contrasts_df.filter(pl.col("role") == "confirmatory")
                .select("family", "ews_model", "level", OFFSET_COL, "value_a", "value_b",
                        "diff", "diff_lo", "diff_hi", "p_holm", "reject")
            )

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
        # the label loader's steps - None unless this run fetched the labels
        "label_flow": label_state["flow"].to_dicts() if "flow" in label_state else None,
        "flow": flow.to_dicts(),
        "offsets": offsets,
        # resolved here, not just referenced, so a run stays self-describing even if the
        # eval config later moves
        "operating_points": {
            "fixed_sensitivity": fixed_sens,
            "fixed_specificity": fixed_spec,
            "threshold_probability": p_t,
        },
        "min_positives": min_positives(eval_cfg),
        "bootstrap": boot,
        "missing_score": missing_mode,
        "triage_baseline": triage,
        "minimum_observed_slots": min_slots,
        "contrasts": contrast_cfg and {
            "file": str(contrasts_path) if contrasts_path else None,
            **contrast_cfg,
            "tests": [
                {
                    "family": contrast.family,
                    "ews_model": contrast.ews_model,
                    "level": contrast.level,
                    OFFSET_COL: contrast.offset,
                    "arm_a": contrast.arm_a.label,
                    "arm_b": contrast.arm_b.label,
                }
                for contrast in contrasts
            ],
        },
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
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nMetrics: {run_dir / 'metrics.parquet'} ({metrics.height:,} rows, "
          f"{metrics['value_col'].n_unique()} columns x {len(offsets)} offsets x 2 cohorts)")


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
