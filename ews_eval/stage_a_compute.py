import argparse
import itertools
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
import yaml
import os
from pathlib import Path
import polars as pl
from ews_eval.cache import (
    CacheEntry,
    ParquetCache,
    base_payload,
    cohort_payload,
    earlywarn_fingerprint,
    fingerprint,
    parse_strategy,
    scored_payload,
)
from ews_eval.data import io, load_cohort
from ews_eval.data.contract import ID_COL
from ews_eval.scoring.ews import score_ews, required_parameters
from ews_eval.scoring.masking import apply_mask

DEFAULT_CACHE_DIR = os.path.join("outputs", "cache")
DEFAULT_RUNS_DIR = os.path.join("outputs", "runs")

RUN_TIMESTAMP = "%Y%m%d_%H%M%S"


def make_run_dir(runs_dir: str | Path, yaml_path: str | Path, kind: str,
                 eval_path: str | Path | None = None) -> Path:
    """Create and return `<runs_dir>/<config>/<kind>[/<eval>]/<timestamp>`.

    Every stage writes its run record through here. Flat `<config>_<eval>_<kind>_<ts>`
    names put every run of every config into one listing that no longer reads; the same
    components as nested directories keep one config's history together and leave each
    leaf sorted by time. The eval level exists only for the stages that take an eval
    config - a Stage A or Stage B-tech run is a property of the experiment config alone.

    A second run in the same second gets `<timestamp>_02`, `_03`, ... instead of sharing the
    directory and overwriting the first run's manifest. The zero-padded suffix keeps lexical
    order chronological, and `mkdir` without `exist_ok` claims a name atomically, so parallel
    processes never share one either.
    """
    parts = [Path(yaml_path).stem, kind]
    if eval_path is not None:
        parts.append(Path(eval_path).stem)
    parent = Path(runs_dir).joinpath(*parts)
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(RUN_TIMESTAMP)
    run_dir = parent / stamp
    suffix = 1
    while True:
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            suffix += 1
            run_dir = parent / f"{stamp}_{suffix:02d}"


def run_label(run_dir: Path, runs_dir: str | Path) -> str:
    """How a run names itself in a report header: its path below the runs directory.

    The leaf alone is a bare timestamp now, so the manifest carries the whole path and
    the report reads it back from there rather than from the directory name.
    """
    return run_dir.relative_to(runs_dir).as_posix()


@dataclass
class PlanItem:
    """One (ews, mask, imputation, gap) combination and where its parquet lives."""
    ews_model: str
    mask_cfg: dict
    imputation_strategy: str | None
    gap_strategy: str | None
    features: list[str]
    base_hash: str
    mask_entry: CacheEntry | None
    scored_entry: CacheEntry
    reused: bool = False
    skip_reason: dict | None = None

    def describe(self) -> str:
        return (
            f"EWS: {self.ews_model} | MASK: {self.mask_cfg['id']} | "
            f"IMPUTATION: {self.imputation_strategy} | SCORE GAPS: {self.gap_strategy}"
        )


def build_plan(cfg: dict, cache: ParquetCache, earlywarn_fp: dict) -> tuple[CacheEntry, list[PlanItem]]:
    """Resolve every combination to its cache entries.

    Purely config-driven - no data is touched, so this also powers --dry-run.
    """
    cohort_entry = cache.entry(kind="cohort", name="cohort", payload=cohort_payload(cfg["dataset"]))
    normalize = cfg.get("normalize", False)
    enabled_masks = [mask for mask in cfg["masks"] if mask.get("enabled", True)]

    items: list[PlanItem] = []
    for ews_cfg in cfg["ews_models"]:
        features = required_parameters(ews_cfg)

        for mask_cfg in enabled_masks:
            base = base_payload(cohort_entry.digest, mask_cfg, features)
            base_hash = fingerprint(base)

            mask_entry = None
            if mask_cfg["id"] not in ("full", "none"):
                # same payload as the base: the mask *is* what makes the base
                mask_entry = cache.entry(kind="masks", name=f"mask_{mask_cfg['id']}", payload=base)

            for imputer_cfg, gap_cfg in itertools.product(
                cfg["imputation_strategies"], cfg["gap_strategies"]
            ):
                imputer_cfg = parse_strategy(imputer_cfg)
                gap_cfg = parse_strategy(gap_cfg)

                if mask_cfg["id"] == "full" and (imputer_cfg is not None or gap_cfg is not None):
                    continue

                name = f"{ews_cfg}_{mask_cfg['id']}_{imputer_cfg}_{gap_cfg}"
                scored_entry = cache.entry(
                    kind="scored",
                    name=name,
                    payload=scored_payload(
                        base_hash,
                        ews_cfg,
                        imputer_cfg,
                        gap_cfg,
                        normalize,
                        earlywarn_fp,
                    ),
                )
                items.append(
                    PlanItem(
                        ews_model=ews_cfg,
                        mask_cfg=mask_cfg,
                        imputation_strategy=imputer_cfg,
                        gap_strategy=gap_cfg,
                        features=features,
                        base_hash=base_hash,
                        mask_entry=mask_entry,
                        scored_entry=scored_entry,
                    )
                )

    return cohort_entry, items


def apply_full_filter(df: pl.DataFrame, features: list[str]) -> pl.DataFrame:
    """Keep only the complete cases: patients whose every row carrying a required feature
    carries all of them.

    Rows without any required feature - the empty slots the grid inserts, or a minute
    with only glucose - feed no score and are ignored; counting them as incomplete left
    the arm empty on every 1-minute grid. A patient needs at least one complete row.

    Only the required features the cohort carries are judged: a parameter the dataset never
    records (temp in NEMSIS, avpu in MC-MED and MIMIC) excludes no one, as every other arm
    leaves it unscored. A cohort that carries none of them has no complete case.
    """
    # a parameter the dataset never records is left out, as every other arm leaves it unscored
    features = [col for col in features if col in df.columns]
    if not features:
        # nothing the ruleset needs is recorded: no patient can be complete
        return df.clear()

    complete_row = pl.all_horizontal(pl.col(features).is_not_null())
    measured_row = pl.any_horizontal(pl.col(features).is_not_null())
    return df.filter(
        (complete_row | ~measured_row).all().over(ID_COL) & complete_row.any().over(ID_COL)
    )


def diagnose_empty_cohort(df: pl.DataFrame, features: list[str]) -> dict:
    """Why no patient made it into the scorable cohort.

    An empty arm is a statement about the *cohort*, not about the ruleset: some
    parameter the ruleset requires is too sparse for any trajectory to carry it end to
    end, or the cohort records none of them. A parameter absent from the dataset is not
    judged (apply_full_filter) and blocks no one.
    """
    rows, patients = df.height, df[ID_COL].n_unique()
    absent = [col for col in features if col not in df.columns]
    present = [col for col in features if col in df.columns]

    diagnosis = {
        "rows": rows,
        "patients": patients,
        "required": list(features),
        "absent": absent,
    }
    if patients == 0:
        diagnosis["verdict"] = "the cohort is empty before any filter"
        return diagnosis

    # one row per patient, one flag per parameter: is it there in every row that carries
    # any required parameter - the rows apply_full_filter judges
    measured = pl.any_horizontal(pl.col(present).is_not_null()) if present else pl.lit(False)
    complete = df.filter(measured).group_by(ID_COL).agg(
        pl.col(col).is_not_null().all().alias(col) for col in present
    )

    def survivors(cols: list[str]) -> int:
        """Patients apply_full_filter keeps if only `cols` were required - all if none are."""
        if not cols:
            return patients
        return apply_full_filter(df, cols)[ID_COL].n_unique()

    null_rows = (
        df.filter(measured).select(pl.col(col).is_null().mean().alias(col) for col in present)
        .row(0, named=True)
        if present else {}
    )

    per_parameter = {}
    for col in features:
        per_parameter[col] = {
            "in_cohort": col in present,
            # no measured row at all leaves the mean undefined - nothing was there
            "null_rows": float(null_rows.get(col) if null_rows.get(col) is not None else 1.0),
            "complete_patients": int(complete[col].sum()) if col in present else 0,
            # the remaining features, absent ones included - apply_full_filter skips those
            "patients_if_dropped": survivors([other for other in features if other != col]),
        }

    diagnosis["per_parameter"] = per_parameter
    diagnosis["unblocking"] = sorted(
        (col for col, stats in per_parameter.items() if stats["patients_if_dropped"] > 0),
        # on a tie, the parameter fewest patients are complete on is the one to blame
        key=lambda col: (-per_parameter[col]["patients_if_dropped"],
                         per_parameter[col]["complete_patients"]),
    )

    parts = []
    if not present:
        parts.append("the cohort carries none of the ruleset's parameters")

    scarcest = min(present, key=lambda col: per_parameter[col]["complete_patients"], default=None)
    if scarcest is not None and per_parameter[scarcest]["complete_patients"] < patients:
        got = per_parameter[scarcest]["complete_patients"]
        parts.append(
            f"{scarcest} is complete for {got:,} of {patients:,} patients "
            f"({got / patients:.2%})"
        )

    if diagnosis["unblocking"]:
        best = diagnosis["unblocking"][0]
        parts.append(
            f"dropping {best} alone would leave "
            f"{per_parameter[best]['patients_if_dropped']:,} scorable patients"
        )
    elif present:
        parts.append("no single parameter explains it - the gaps are spread across several")

    diagnosis["verdict"] = "; ".join(parts) or "the complete-case filter kept no patient"
    return diagnosis


def print_diagnosis(diagnosis: dict, indent: str = "    ") -> None:
    """The diagnosis as the run log shows it - the manifest keeps the full dict."""
    print(f"{indent}cohort: {diagnosis['rows']:,} rows, {diagnosis['patients']:,} patients")
    print(f"{indent}required: {', '.join(diagnosis['required']) or '-'}")
    if diagnosis["absent"]:
        print(f"{indent}not in the cohort at all: {', '.join(diagnosis['absent'])}")

    if diagnosis.get("per_parameter"):
        print(f"{indent}{'parameter':<12}{'null (meas.)':>12}{'complete patients':>20}"
              f"{'if not required':>18}")
        for col, stats in diagnosis["per_parameter"].items():
            share = stats["complete_patients"] / max(diagnosis["patients"], 1)
            complete = f"{stats['complete_patients']:,} ({share:.1%})"
            print(f"{indent}{col:<12}{stats['null_rows']:>12.2%}{complete:>20}"
                  f"{stats['patients_if_dropped']:>18,}")
    print(f"{indent}verdict: {diagnosis['verdict']}")


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run Stage A of ews_eval")
    parser.add_argument(
        "--yaml",
        type=str,
        required=True,
        help="Path to the experiment config file (e.g., configs/dev_test.yaml)"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help=f"Where the content-addressed parquets live (default: {DEFAULT_CACHE_DIR})"
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=DEFAULT_RUNS_DIR,
        help=f"Where per-run manifests are written (default: {DEFAULT_RUNS_DIR})"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing cache entries and recompute everything"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report what would be computed vs. reused, then exit"
    )
    parser.add_argument(
        "--earlywarn-fingerprint",
        choices=["commit", "version", "ignore"],
        default=None,
        help="Override cache.earlywarn_fingerprint from the config"
    )
    parser.add_argument(
        "--ews",
        nargs="+",
        default=None,
        help="Only score these of the config's ews_models - to split one config over parallel "
             "processes. Every cache key is per combination, so the parts add up to the full run "
             "and Stage B is run on the unchanged config. Build the cohort first (one process), "
             "the others would otherwise compute it concurrently."
    )
    args = parser.parse_args()

    # Load configuration from YAML file
    print(f"Load Config: {args.yaml}")
    with open(args.yaml, 'r') as f:
        cfg = yaml.safe_load(f)
    if args.ews:
        unknown = [ews for ews in args.ews if ews not in cfg["ews_models"]]
        if unknown:
            raise SystemExit(f"--ews {unknown} not in the config's ews_models {cfg['ews_models']}")
        cfg["ews_models"] = [ews for ews in cfg["ews_models"] if ews in args.ews]
        print(f"Restricted to ews_models {cfg['ews_models']}")

    cache_cfg = cfg.get("cache") or {}
    force = args.force or not cache_cfg.get("enabled", True)
    ew_mode = args.earlywarn_fingerprint or cache_cfg.get("earlywarn_fingerprint", "commit")
    earlywarn_fp = earlywarn_fingerprint(ew_mode)

    cache = ParquetCache(args.cache_dir, force=force)
    cohort_entry, items = build_plan(cfg, cache, earlywarn_fp)

    print(f"Cache: {cache.root}" + (" (force: recomputing everything)" if force else ""))
    print(f"earlywarn ({ew_mode}): {earlywarn_fp or 'not fingerprinted'}")
    print(f"Cohort: {cohort_entry.path.name} ({'reuse' if cohort_entry.hit else 'compute'})")

    hits = sum(1 for item in items if item.scored_entry.hit)
    print(f"Combinations: {len(items)} total, {hits} cached, {len(items) - hits} to compute")

    if args.dry_run:
        for item in items:
            print(f"  {'reuse ' if item.scored_entry.hit else 'compute'}  {item.describe()}"
                  f"  ->  {item.scored_entry.path.name}")
        return

    # The cohort is only loaded once something actually needs it
    cohort_state: dict = {}

    def build_cohort() -> pl.DataFrame:
        io.steps.clear()
        df = load_cohort(cfg["dataset"])
        io.log("final cohort, upsampled to the grid", df)
        cohort_state["flow"] = pl.DataFrame(io.steps)
        return df

    def get_cohort() -> pl.DataFrame:
        if "df" not in cohort_state:
            df, reused = cohort_entry.get_or_compute(
                build_cohort,
                context={"config": args.yaml},
            )
            print(f"Cohort {'reused' if reused else 'computed'}: "
                  f"{df.height:,} rows, {df[ID_COL].n_unique():,} patients")
            cohort_state["df"] = df
            cohort_state["reused"] = reused
        return cohort_state["df"]

    for _, group in itertools.groupby(
        items, key=lambda i: (i.ews_model, i.mask_cfg["id"], i.base_hash) # the ews, the mask, the cohort
    ):
        # group = settings with the same ews, mask, and cohort; only imputation/gap differ
        todo = []
        for item in group:
            if item.scored_entry.hit:
                item.reused = True
                print(f"Reuse: {item.describe()}")
            else:
                todo.append(item)

        if not todo:
            continue

        # Build the frame that goes into scoring once per (ews, mask), for all imputation/gap combinations (using the first element)
        head = todo[0]
        mask_id = head.mask_cfg["id"]
        print(f"Base: {head.ews_model} | {mask_id} | features={head.features}")

        if mask_id == "full":
            cohort_df = get_cohort()
            base_df = apply_full_filter(cohort_df, head.features)
            total = cohort_df[ID_COL].n_unique()
            if total:
                kept = base_df[ID_COL].n_unique()
                print(f"  complete cases: {kept:,} of {total:,} patients ({kept / total:.2%})")
        elif mask_id == "none":
            base_df = get_cohort()
        else:
            # masking (mcar, mnar_x) is applied to the cohort to produce the base_df for scoring
            base_df, mask_df = apply_mask(get_cohort(), head.mask_cfg, head.features)
            if head.mask_entry.hit:
                print(f"  mask exists: {head.mask_entry.path.name}")
            else:
                head.mask_entry.write(
                    mask_df,
                    context={"ews_model": head.ews_model, "mask_id": mask_id},
                )
                print(f"  mask written: {head.mask_entry.path.name}")

        if base_df.height == 0:
            diagnosis = diagnose_empty_cohort(get_cohort(), head.features)
            for item in todo:
                item.skip_reason = diagnosis
            print(f"  Skip: ews:{head.ews_model} (mask: {mask_id}) - no scorable patient.")
            print_diagnosis(diagnosis)
            continue

        for item in todo:
            print(f"Run: {item.describe()}")
            scored_df = score_ews(
                base_df,
                ews_model=item.ews_model,
                imputation_strategy=item.imputation_strategy,
                gap_strategy=item.gap_strategy,
                normalize=bool(cfg.get("normalize", False)),
            )
            item.scored_entry.write(
                scored_df,
                context={
                    "ews_model": item.ews_model,
                    "mask_id": mask_id,
                    "imputation_strategy": item.imputation_strategy,
                    "gap_strategy": item.gap_strategy,
                    # the build that scored it, whatever the fingerprint mode keys the cache on
                    "earlywarn": earlywarn_fingerprint("commit"),
                },
            )
            print(f"  wrote {item.scored_entry.path.name} ({scored_df.height:,} rows)")

    # Per-run record: config snapshot + where every combination is located (entry point for stage B)
    run_dir = make_run_dir(args.runs_dir, args.yaml, "compute")
    shutil.copyfile(args.yaml, run_dir / "config.yaml")

    manifest = {
        "run": run_label(run_dir, args.runs_dir),
        "config": args.yaml,
        "created": datetime.now().isoformat(timespec="seconds"),
        "ews_filter": args.ews,  # None = the whole config
        "cache_dir": str(cache.root),
        # the installed build, recorded even when the mode leaves it out of the cache key
        "earlywarn": {"mode": ew_mode, **earlywarn_fingerprint("commit")},
        "cohort": {
            "hash": cohort_entry.digest,
            "path": str(cohort_entry.path),
            "reused": cohort_state.get("reused"),
        },
        # the loader's steps for a flow diagram - None unless this run built the cohort
        "cohort_flow": cohort_state["flow"].to_dicts() if "flow" in cohort_state else None,
        "runs": [
            {
                "ews_model": item.ews_model,
                "mask_id": item.mask_cfg["id"],
                "imputation_strategy": item.imputation_strategy,
                "gap_strategy": item.gap_strategy,
                "base_hash": item.base_hash,
                "mask_path": str(item.mask_entry.path) if item.mask_entry else None,
                "scored_hash": item.scored_entry.digest,
                "scored_path": str(item.scored_entry.path),
                "reused": item.reused,
            }
            for item in items
            # --force can leave a parquet from an earlier run next to an arm that just
            # came out empty; the two lists stay disjoint
            if item.scored_entry.path.exists() and not item.skip_reason
        ],
        "skipped": [
            {
                "ews_model": item.ews_model,
                "mask_id": item.mask_cfg["id"],
                "imputation_strategy": item.imputation_strategy,
                "gap_strategy": item.gap_strategy,
                "base_hash": item.base_hash,
                "scored_hash": item.scored_entry.digest,
                "reason": item.skip_reason,
            }
            for item in items
            if item.skip_reason
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    unscorable = f", {len(manifest['skipped'])} unscorable" if manifest["skipped"] else ""
    print(f"Manifest: {run_dir / 'manifest.json'} "
          f"({len(manifest['runs'])} combinations{unscorable})")


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
