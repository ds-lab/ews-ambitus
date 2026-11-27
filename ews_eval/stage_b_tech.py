import argparse
import json
import shutil
from datetime import datetime

import polars as pl
import yaml

from ews_eval.cache import CacheEntry, ParquetCache, earlywarn_fingerprint
from ews_eval.contract import score_col
from ews_eval.evaluation.technical_error import (
    LEVEL_COL,
    METRIC_COLS,
    REF_COL,
    REFERENCES,
    SPREAD_COLS,
    TARGET_COL,
    technical_error,
)
from ews_eval.stage_a_compute import (
    DEFAULT_CACHE_DIR,
    DEFAULT_RUNS_DIR,
    PlanItem,
    build_plan,
    make_run_dir,
    run_label,
)

# `full` filters the cohort instead of masking it and `none` is the reference itself, so
# neither is an ablation this stage can measure.
REFERENCE_MASK = "none"
NOT_ABLATIONS = ("full", REFERENCE_MASK)

# The dimensions a technical-error row can be split by, mirroring `report.FACET_COLS`.
FACET_COLS = ["ews_model", "mask_id", "imputation_strategy", "gap_strategy"]

PROVENANCE_COLS = ["scored_hash", "ref_hash"]


def plan_index(items: list[PlanItem]) -> dict[tuple, PlanItem]:
    """Every combination by (ews, mask, imputation, gap) - how a reference is found."""
    return {
        (item.ews_model, item.mask_cfg["id"], item.imputation_strategy, item.gap_strategy): item
        for item in items
    }


def resolve_references(
    item: PlanItem, by_key: dict[tuple, PlanItem]
) -> tuple[dict[str, PlanItem], list[str]]:
    """The two `mask_id: none` runs this ablation is measured against, and what is missing.

    `build_plan` emits a combination for every (mask, imputation, gap) triple, so a miss is
    a config that disabled the `none` mask rather than one that skipped a strategy - but it
    is reported per ablation instead of raising, so one gap does not hide the rest.
    """
    wanted = {
        "unimputed": (item.ews_model, REFERENCE_MASK, None, None),
        "matched": (
            item.ews_model, REFERENCE_MASK, item.imputation_strategy, item.gap_strategy
        ),
    }
    found = {name: by_key[key] for name, key in wanted.items() if key in by_key}
    missing = [name for name in wanted if name not in found]
    missing += [
        name for name, ref in found.items() if not ref.scored_entry.path.exists()
    ]
    return found, missing


def resolve_score_cols(ews_model: str, entries: list[CacheEntry]) -> dict[str, str]:
    """Target name -> score column, for the columns *every* frame carries.

    The ruleset's total only. earlywarn also writes a normalized total, and Stage A still
    computes it - the clinical stage uses it to put rulesets of different scales on one
    axis - but its denominator is the sum of `max_score` over the parameters scoreable in
    that row, so the mask moves the denominator as well as the numerator. What comes out
    is not a reconstruction error; see `report.tech.EXCLUDED_TARGETS` for the arithmetic
    and the numbers. It is left out here so a new run does not write rows that the report
    layer only has to throw away again.
    """
    candidates = {"total": score_col(ews_model)}
    available = set.intersection(*(set(entry.columns()) for entry in entries))
    resolved = {name: col for name, col in candidates.items() if col in available}

    if "total" not in resolved:
        raise SystemExit(
            f"no column {candidates['total']!r} shared by the ablated frame and its "
            f"references - one of them holds {sorted(available)}."
        )
    return resolved


def resolve_features(
    mask_entry: CacheEntry, features: list[str], scored_cols: set[str]
) -> tuple[list[str], dict[str, str]]:
    """The parameters that were actually ablated, and why the others were not.

    A ruleset's parameter list is not the list of parameters that got masked. `apply_mask`
    masks numeric columns only, so `avpu` is scored but never ablated; and a parameter the
    cohort does not carry at all (`temp` in NEMSIS) is neither. Both would otherwise show up
    as targets with no masked cell and null metrics.
    """
    mask_cols = set(mask_entry.columns())
    dropped = {
        feature: "not in the mask" if feature not in mask_cols else "not scored"
        for feature in features
        if feature not in mask_cols or feature not in scored_cols
    }
    present = [feature for feature in features if feature not in dropped]
    if not present:
        return [], dropped

    # one boolean pass: a column can exist and still never have been drawn from
    any_masked = (
        mask_entry.scan()
        .select([pl.col(feature).any().alias(feature) for feature in present])
        .collect(engine="streaming")
        .row(0, named=True)
    )
    for feature in present:
        if not any_masked[feature]:
            dropped[feature] = "no cell masked"

    return [feature for feature in present if any_masked[feature]], dropped


def _f(value: float | None, precision: int = 4) -> str:
    return "null" if value is None else f"{value:+.{precision}f}"


def report_combination(metrics: pl.DataFrame, score_cols: dict[str, str]) -> None:
    """The row-level slice, which is what tells you whether a combination looks sane."""
    row_level = metrics.filter(pl.col(LEVEL_COL) == "row")

    for record in row_level.filter(pl.col(REF_COL) == "unimputed").iter_rows(named=True):
        # n_masked > n_reference means the ruleset could not score cells that were
        # observed - not the strategy's doing, so it is shown apart from the coverage
        unscoreable = record["n_masked"] - record["n_reference"]
        print(f"    {record[TARGET_COL]:<17} cov {_f(record['coverage'], 3)}  "
              f"bias {_f(record['bias'])}  mae {_f(record['mae'])}  rmse {_f(record['rmse'])}  "
              f"n {record['n_covered']:,}/{record['n_reference']:,}"
              + (f"  ({unscoreable:,} unscoreable)" if unscoreable else ""))

    # parameters are reference-invariant, so only the scores are worth repeating
    for record in row_level.filter(
        (pl.col(REF_COL) == "matched") & pl.col(TARGET_COL).is_in(list(score_cols))
    ).iter_rows(named=True):
        print(f"    {record[TARGET_COL] + ' (matched)':<17} {'':>9}  "
              f"bias {_f(record['bias'])}  mae {_f(record['mae'])}  rmse {_f(record['rmse'])}")


def main():
    parser = argparse.ArgumentParser(description="Run Stage B-tech of ews_eval")
    parser.add_argument(
        "--yaml",
        type=str,
        required=True,
        help="Path to the experiment config file (the same one Stage A ran)"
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
        "--dry-run",
        action="store_true",
        help="Only report which ablations are measurable, then exit"
    )
    parser.add_argument(
        "--earlywarn-fingerprint",
        choices=["commit", "version", "ignore"],
        default=None,
        help="Override cache.earlywarn_fingerprint from the config"
    )
    args = parser.parse_args()

    print(f"Load Config: {args.yaml}")
    with open(args.yaml, "r") as f:
        cfg = yaml.safe_load(f)

    cache_cfg = cfg.get("cache") or {}
    ew_mode = args.earlywarn_fingerprint or cache_cfg.get("earlywarn_fingerprint", "commit")
    earlywarn_fp = earlywarn_fingerprint(ew_mode)

    cache = ParquetCache(args.cache_dir)
    cohort_entry, items = build_plan(cfg, cache, earlywarn_fp)

    print(f"Cache: {cache.root}")
    print(f"earlywarn ({ew_mode}): {earlywarn_fp or 'not fingerprinted'}")

    if not cohort_entry.path.exists():
        raise SystemExit(f"No cohort at {cohort_entry.path} - run Stage A for this config first.")
    if not any(item.mask_cfg["id"] == REFERENCE_MASK for item in items):
        raise SystemExit(f"This config has no enabled `id: \"{REFERENCE_MASK}\"` mask.")

    # An ablation is measurable when its own scores, its mask and both references are on disk
    by_key = plan_index(items)
    ready: list[tuple[PlanItem, dict[str, PlanItem]]] = []
    blocked: list[tuple[PlanItem, str]] = []
    for item in items:
        if item.mask_cfg["id"] in NOT_ABLATIONS:
            continue
        if not item.scored_entry.path.exists():
            blocked.append((item, "not scored"))
            continue
        if item.mask_entry is None or not item.mask_entry.path.exists():
            blocked.append((item, "no mask on disk"))
            continue

        references, missing = resolve_references(item, by_key)
        if missing:
            blocked.append((item, f"reference unavailable: {', '.join(missing)}"))
            continue
        ready.append((item, references))

    print(f"Ablations: {len(ready)} measurable, {len(blocked)} blocked")
    for item, why in blocked:
        print(f"  blocked  {item.describe()}  ({why})")
    if not ready:
        raise SystemExit("Nothing to measure - run Stage A for this config first.")
    if args.dry_run:
        for item, references in ready:
            print(f"  ready    {item.describe()}")
            for name, ref in references.items():
                print(f"             {name:<10} {ref.scored_entry.path.name}")
        return

    print(f"References: {', '.join(REFERENCES)} (both, as a `{REF_COL}` column)")

    all_metrics: list[pl.DataFrame] = []

    for item, references in ready:
        print(f"Tech: {item.describe()}")

        entries = [item.scored_entry, *(ref.scored_entry for ref in references.values())]
        score_cols = resolve_score_cols(item.ews_model, entries)
        features, dropped = resolve_features(
            item.mask_entry, item.features, set(item.scored_entry.columns())
        )
        detail = ", ".join(f"{name} ({why})" for name, why in dropped.items())
        print(f"    params : {', '.join(features) or '-'}"
              + (f"  |  dropped: {detail}" if dropped else ""))
        print(f"    scores : {', '.join(score_cols.values())}")

        if not features:
            print("    Skip: the mask removed nothing this ruleset scores.")
            continue

        metrics = technical_error(
            item.mask_entry.scan(),
            {name: ref.scored_entry.scan() for name, ref in references.items()},
            item.scored_entry.scan(),
            features,
            score_cols,
        )
        if metrics.height == 0:
            print("    Skip: no row carries a masked parameter.")
            continue

        ref_hashes = {name: ref.scored_entry.digest for name, ref in references.items()}
        metrics = metrics.with_columns(
            pl.lit(item.ews_model, dtype=pl.String).alias("ews_model"),
            pl.lit(item.mask_cfg["id"], dtype=pl.String).alias("mask_id"),
            pl.lit(item.imputation_strategy, dtype=pl.String).alias("imputation_strategy"),
            pl.lit(item.gap_strategy, dtype=pl.String).alias("gap_strategy"),
            pl.lit(item.scored_entry.digest, dtype=pl.String).alias("scored_hash"),
            pl.col(REF_COL).replace_strict(ref_hashes, return_dtype=pl.String).alias("ref_hash"),
        ).select(FACET_COLS + METRIC_COLS + SPREAD_COLS + PROVENANCE_COLS)

        pooled = metrics.filter(
            (pl.col(LEVEL_COL) == "row") & (pl.col(REF_COL) == "unimputed")
        )
        print(f"    aligned: {pooled['n_masked'].max():,} rows with a masked parameter, "
              f"{pooled['n_patients'].max():,} patients")
        report_combination(metrics, score_cols)
        all_metrics.append(metrics)

    if not all_metrics:
        raise SystemExit("No metrics produced - every ablation was skipped.")

    metrics = pl.concat(all_metrics)

    # Per-run record: the config plus the tidy metrics, ready to plot.
    run_dir = make_run_dir(args.runs_dir, args.yaml, "tech")
    shutil.copyfile(args.yaml, run_dir / "config.yaml")
    metrics.write_parquet(run_dir / "tech_metrics.parquet")

    manifest = {
        "run": run_label(run_dir, args.runs_dir),
        "config": args.yaml,
        "created": datetime.now().isoformat(timespec="seconds"),
        "cache_dir": str(cache.root),
        # the installed build; each combination below names the one that scored it
        "earlywarn": {"mode": ew_mode, **earlywarn_fingerprint("commit")},
        "cohort": {"hash": cohort_entry.digest, "path": str(cohort_entry.path)},
        "references": list(REFERENCES),
        "levels": sorted(metrics[LEVEL_COL].unique().to_list()),
        "ablations": [
            {
                "ews_model": item.ews_model,
                "mask_id": item.mask_cfg["id"],
                "imputation_strategy": item.imputation_strategy,
                "gap_strategy": item.gap_strategy,
                "mask_path": str(item.mask_entry.path),
                "scored_hash": item.scored_entry.digest,
                # None: scored before Stage A recorded its earlywarn build
                "earlywarn": item.scored_entry.context().get("earlywarn"),
                "references": {
                    name: ref.scored_entry.digest for name, ref in references.items()
                },
            }
            for item, references in ready
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nMetrics: {run_dir / 'tech_metrics.parquet'} ({metrics.height:,} rows, "
          f"{metrics[TARGET_COL].n_unique()} targets x {len(REFERENCES)} references "
          f"x {metrics[LEVEL_COL].n_unique()} levels)")
    print(f"Report: python -m ews_eval.make_report --run {run_dir}")


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
