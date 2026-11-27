"""
Missingness Analysis: evaluate patterns for missingness in the raw cohort across labels.

Reads what Stage A and Stage B already put in the cache - the cohort and the labels of one
endpoint - and joins them into the frame the missingness statistics run on: every cohort row
with the label of its patient next to it. The join gets its own cache entry, so re-running
this while the two configs are unchanged reads one parquet and touches neither input.
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml
from imperfekt import Imperfekt

from ews_eval.cache import CacheEntry, ParquetCache, analysis_payload, cohort_payload
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL, vital_columns
from ews_eval.evaluation.completeness import run_completeness
from ews_eval.evaluation.missingness_shift import SHIFT_FILE, missingness_shift
from ews_eval.evaluation.windowing import time_offsets
from ews_eval.scoring.ews import required_parameters
from ews_eval.stage_a_compute import (
    DEFAULT_CACHE_DIR,
    DEFAULT_RUNS_DIR,
    make_run_dir,
    run_label,
)
from ews_eval.stage_b_evaluate import align, build_labels, label_entry, load_eval_cfg

EVAL_CONFIG_DIR = Path(__file__).parent / "configs" / "eval"


def analysis_entry(
    cache: ParquetCache, cohort_entry: CacheEntry, labels_entry: CacheEntry, label_cfg: dict
) -> CacheEntry:
    """Where the cohort joined to this endpoint's labels lives in the cache.

    A digest comes from the payload and never from the data, so this resolves while both
    inputs are still untouched - which is what lets a hit skip reading either of them.
    """
    return cache.entry(
        kind="analysis",
        name=f"analysis_{label_cfg.get('type', 'unknown')}",
        payload=analysis_payload(cohort_entry.digest, labels_entry.digest),
    )


def main():
    parser = argparse.ArgumentParser(description="Run the missingness analysis of ews_eval")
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
        help=f"Path to the evaluation config defining the endpoint (e.g. {EVAL_CONFIG_DIR}/icu_30min.yaml)"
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
        "--force",
        action="store_true",
        help="Rebuild the aligned frame even if it is cached"
    )
    parser.add_argument(
        "--refresh-labels",
        action="store_true",
        help="Re-fetch the labels even if they are cached (implies --force)"
    )
    parser.add_argument(
        "--fresh-min",
        type=int,
        default=15,
        help="Window of the 'fresh' completeness variant: every parameter of an EWS seen "
             "within the last N minutes (default: 15, 0 skips it)"
    )
    args = parser.parse_args()

    print(f"Load Config: {args.yaml} + {args.eval}")
    with open(args.yaml, "r") as f:
        cfg = yaml.safe_load(f)
    eval_cfg = load_eval_cfg(args.eval)
    label_cfg = eval_cfg["label"]

    cache_cfg = cfg.get("cache") or {}
    disabled = not cache_cfg.get("enabled", True)

    cache = ParquetCache(args.cache_dir)
    label_cache = ParquetCache(args.cache_dir, force=args.refresh_labels or disabled)
    # a re-fetch writes back to the *same* label digest, so the analysis payload does not
    # change and a stale aligned frame would otherwise survive its own input being replaced
    analysis_cache = ParquetCache(
        args.cache_dir, force=args.force or args.refresh_labels or disabled
    )

    cohort_entry = cache.entry(
        kind="cohort", name="cohort", payload=cohort_payload(cfg["dataset"])
    )
    labels_entry = label_entry(cfg["dataset"], label_cfg, label_cache, cohort_entry)
    entry = analysis_entry(analysis_cache, cohort_entry, labels_entry, label_cfg)

    print(f"Cache: {cache.root}")

    if not cohort_entry.path.exists():
        raise SystemExit(f"No cohort at {cohort_entry.path} - run Stage A for this config first.")

    print(f"Cohort:   {cohort_entry.path.name}")
    print(f"Label:    {label_cfg} -> {labels_entry.path.name}"
          f" ({'reuse' if labels_entry.hit else 'fetch'})")
    print(f"Analysis: {entry.path.name} ({'reuse' if entry.hit else 'compute'})")

    def build_analysis() -> pl.DataFrame:
        """Everything the cached frame makes unnecessary - only called on a miss."""
        labels_df, reused = labels_entry.get_or_compute(
            lambda: build_labels(cfg["dataset"], label_cfg, cohort_entry),
            context={"config": args.yaml, "eval_config": args.eval, "label": label_cfg},
        )
        positives = int(labels_df[LABEL_COL].sum())
        print(f"Labels {'reused' if reused else 'fetched'}: {labels_df.height:,} patients, "
              f"{positives:,} positive ({positives / max(labels_df.height, 1):.2%})")

        cohort_df = cohort_entry.read()
        cohort_patients = cohort_df[ID_COL].n_unique()
        print(f"Cohort read: {cohort_df.height:,} rows, {cohort_patients:,} patients")

        aligned_df = align(cohort_df, labels_df)
        if aligned_df.height == 0:
            # raised before `get_or_compute` writes, so an empty frame never enters the cache
            raise SystemExit("No patient has both a trajectory and a label - nothing to analyse.")

        aligned_patients = aligned_df[ID_COL].n_unique()
        print(f"  aligned: {aligned_df.height:,} rows, {aligned_patients:,} patients "
              f"({cohort_patients - aligned_patients:,} unlabelled dropped)")
        return aligned_df

    analysis_df, reused = entry.get_or_compute(
        build_analysis,
        context={"config": args.yaml, "eval_config": args.eval, "label": label_cfg},
    )

    print(f"Analysis {'reused' if reused else 'computed'}: {analysis_df.height:,} rows, "
          f"{analysis_df[ID_COL].n_unique():,} patients")

    # Stage B's `reaching_end` cohort and only the part of it Stage B evaluates: patients whose
    # trajectory reaches t0 + last offset, cut to [t0, t0 + last offset] - the same rule as
    # in `summarize_windows`. The cached frame stays whole, so neither is in its key.
    max_offset = time_offsets(eval_cfg)[-1]
    t0 = pl.col(CLOCK_COL).min().over(ID_COL)
    t_end = pl.col(CLOCK_COL).max().over(ID_COL)
    analysis_df = analysis_df.filter(t0 + pl.duration(minutes=max_offset) <= t_end).filter(
        pl.col(CLOCK_COL) <= t0 + pl.duration(minutes=max_offset)
    )
    if analysis_df.height == 0:
        raise SystemExit(f"No patient's trajectory reaches T={max_offset} min - nothing to analyse.")

    # from the frame itself, so the numbers are the same whether it was just built or reused
    patients = analysis_df[ID_COL].n_unique()
    positives = int(analysis_df.unique(subset=[ID_COL])[LABEL_COL].sum())
    # only the vitals an EWS of this run scores - the missingness of the others (glucose,
    # etco2, dbp) says nothing about the scores
    rulesets = {ews: required_parameters(ews) for ews in cfg.get("ews_models", [])}
    ews_parameters = {param for params in rulesets.values() for param in params}
    vitals = [vital for vital in vital_columns(analysis_df) if vital in ews_parameters]
    # the rows where at least one analysed vital was measured, i.e. the grid before upsampling
    occasion_rows = analysis_df.select(
        pl.any_horizontal(pl.col(vitals).is_not_null()).sum()
    ).item()

    print(f"  reaching_end (T={max_offset} min): {analysis_df.height:,} rows, "
          f"{patients:,} patients")
    print(f"  labels : {positives:,} of {patients:,} patients positive "
          f"({positives / patients:.2%})")
    print(f"  vitals : {', '.join(vitals) or '-'}")
    print(f"  occasions: {occasion_rows:,} rows with a measured vital "
          f"({occasion_rows / analysis_df.height:.1%} of the grid)")

    # Per-run record: both configs plus where the frame the analysis runs on is located.
    run_dir = make_run_dir(args.runs_dir, args.yaml, "missingness", args.eval)
    shutil.copyfile(args.yaml, run_dir / "config.yaml")
    shutil.copyfile(args.eval, run_dir / "eval_config.yaml")

    if vitals:
        # Intravariable runs on every grid minute (the share of minutes a vital is missing);
        # irregularity and intervariable only on the occasions - on the grid the rows the
        # upsampling added are all-null and every interval is the grid step
        analyzer = Imperfekt(
            df=analysis_df,
            id_col=ID_COL,
            clock_col=CLOCK_COL,
            cols=vitals,
            save_path=run_dir,
            intervariable_rows="occasions",
        )
        analyzer.run_grouped_analysis(annotation_col=LABEL_COL)
        analyzer.cross_aspect_correlation()

        # Extra test: per vital, the share of slots up to T_max without an observation,
        # positive against negative encounters, Holm over these vitals only
        print("\nMissingness shift: share of slots missing, positive vs negative encounters")
        shift = missingness_shift(analysis_df, vitals)
        shift.write_csv(run_dir / SHIFT_FILE)
        print(shift)

    # How long until each EWS has its full parameter set, per vital and per label
    print("\nCompleteness: time from the first vital to a complete parameter set")
    completeness = run_completeness(
        analysis_df,
        rulesets,
        run_dir / "completeness",
        fresh_min=args.fresh_min or None,
        title=f"{Path(args.yaml).stem} | {Path(args.eval).stem}",
    )

    manifest = {
        "run": run_label(run_dir, args.runs_dir),
        "config": args.yaml,
        "eval_config": args.eval,
        "created": datetime.now().isoformat(timespec="seconds"),
        "cache_dir": str(cache.root),
        "cohort": {"hash": cohort_entry.digest, "path": str(cohort_entry.path)},
        "labels": {"hash": labels_entry.digest, "path": str(labels_entry.path)},
        # the frame stays in the cache - the run points at it instead of copying it
        "analysis": {
            "hash": entry.digest,
            "path": str(entry.path),
            "max_offset_min": max_offset,
            "rows": analysis_df.height,
            "occasion_rows": occasion_rows,
            "patients": patients,
            "positive": positives,
            "vital_columns": vitals,
            "reused": reused,
        },
        "completeness": completeness,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nAnalysis frame: {entry.path}")
    print(f"Manifest: {run_dir / 'manifest.json'}")


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
