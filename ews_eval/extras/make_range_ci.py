"""Paired-bootstrap 95% intervals for the AUROC ranges of NEWS at T_max.

The Baseline Range (`make_baseline_range`) is a point estimate. This gives it an interval, per
dataset x endpoint, for three quantities on the `reaching_end` cohort at T_max:

  h_range            R_h: max - min AUROC of the mean over the handling strategies (none,
                     forward fill, running mean, linear extrapolation, normalization)
  ah_range           R_{a,h}: the same over triage, latest, max, mean and ewm x those
                     strategies (triage has no imputed variant: 22 arms)
  best_minus_triage  the highest arm of R_{a,h} minus triage at T_max without handling

Every draw resamples the patients with replacement once and scores all arms on that same draw
- the pairing - and recomputes each quantity in it: the range is max - min over the arms of
that draw, the best arm is whichever is highest in it. The interval is the 2.5th-97.5th
percentile over the draws; draws and seed are the run's `evaluation.bootstrap`.

A range is a max - min, so its bootstrap distribution sits above the point estimate when arms
lie close together: noise alone spreads them apart. The interval is descriptive - how wide the
range could be in another sample - not a test of whether it is larger than zero.

Two more readings from the same draws, for each of the three quantities:

  null reference     in draw b, each arm's deviation from the full sample, d_b(c) = Q_b(c) -
                     Q(c), and the quantity recomputed on the deviations (R_null_b = max_c d_b(c)
                     - min_c d_b(c); for best - triage, max_c d_b(c) - d_b(triage)). Centering
                     removes every true difference between the arms but keeps their
                     correlation, so R_null is what noise alone produces among equally good
                     arms, as in a max-T procedure. `*_null_q95` is its 95th percentile and
                     `*_exceeds_null` whether the observed quantity lies above it.
  fixed contrast     the two arms at the ends of the full sample (`*_arm_high`, `*_arm_low`)
                     held fixed and differenced in every draw, with the 2.5th-97.5th percentile
                     (`*_fixed_contrast_lo`, `*_fixed_contrast_hi`). Optimistic, since the arms
                     were picked by the very result - a secondary reading only.

Stage B keeps no per-patient values, so this reads the cohort, labels and scored parquets of
the newest run of each endpoint by the hashes in its manifest.json and rebuilds the windows
with Stage B's own functions. The point AUROC of every arm is checked against the run's
metrics.parquet before any draw. Main runs only (no `minimum_observed_slots`).

`uv run python -m ews_eval.extras.make_range_ci outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu`
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse
import yaml

from ews_eval.contract import OFFSET_COL, score_col
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.metrics import (
    DEFAULT_FIXED_SENSITIVITY,
    DEFAULT_FIXED_SPECIFICITY,
    DEFAULT_THRESHOLD_PROBABILITY,
    _metrics_from_batch,
    bootstrap_settings,
    cohorts,
)
from ews_eval.evaluation.triage import triage_windows
from ews_eval.evaluation.windowing import EXPANDING_LABEL, VALUE_COL_FMT, summarize_windows
from ews_eval.extras.make_baseline_range import CONFIGS, HANDLING_MASK, STRATEGY_COLS
from ews_eval.extras.runs import METRICS_FILE, comparison_dir, newest_run, pred_util_dir
from ews_eval.report.runs import NA, REACHING_END_COHORT, load_metrics
from ews_eval.scoring.ews import required_parameters
from ews_eval.stage_b_evaluate import align

EWS = "NEWS"
TRAJECTORY_AGGREGATIONS = ["latest", "max", "mean", "ewm"]
RANGE_AGGREGATION = "mean"  # the fixed aggregation of R_h
# handling config -> (imputation strategy of the scored parquet, score kind); the configs of
# `make_baseline_range` without the gap strategies
HANDLINGS = {
    "none": (None, "raw"),
    "forward": ("forward", "raw"),
    "running-mean": ("running-mean", "raw"),
    "linear-extrapolate": ("linear-extrapolate", "raw"),
    "norm": (None, "norm"),
}
RANGE_ARMS = [f"{RANGE_AGGREGATION}/{config}" for config in HANDLINGS]
CONVENTIONAL = "triage/none"  # the conventional baseline: triage at T_max, no handling
QUANTITIES = ("h_range", "ah_range", "best_minus_triage")
# draws per block: a block holds draws x patients resampling weights in memory
DRAWS_PER_BLOCK = 50
OUTPUT_FILE = "baseline_range_ci.csv"


def auroc_per_draw(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The AUROC of one arm for each row of `weights` (draws x patients: how often each patient
    was drawn), from Stage B's contingency engine - ties count half, as there."""
    # bucket 0 = highest score, the order Stage B sorts in: unique on the negated scores, the
    # inverse is each patient's bucket
    _, bucket_of_patient = np.unique(-scores, return_inverse=True)
    n_patients = len(scores)
    indicator = scipy.sparse.csr_matrix(
        (np.ones(n_patients), (np.arange(n_patients), bucket_of_patient)),
    )
    # (buckets x patients) @ (patients x draws), transposed back to draws x buckets
    positives = (indicator.T @ (weights * labels).T).T
    negatives = (indicator.T @ (weights * (1 - labels)).T).T
    # the operating points do not enter the AUROC
    return _metrics_from_batch(
        np.ascontiguousarray(positives),
        np.ascontiguousarray(negatives),
        fixed_spec=DEFAULT_FIXED_SPECIFICITY,
        fixed_sens=DEFAULT_FIXED_SENSITIVITY,
        p_t=DEFAULT_THRESHOLD_PROBABILITY,
        min_pos=1,
    )["auroc"]


def range_quantities(
    auroc_by_arm: dict[str, np.ndarray],
    range_arms: list[str],
    conventional: str,
) -> dict[str, np.ndarray]:
    """R_h (over `range_arms`), R_{a,h} (over every arm) and best arm - `conventional`, per
    draw: each array in `auroc_by_arm` holds one AUROC per draw."""
    all_arms = np.stack(list(auroc_by_arm.values()))
    handling_arms = np.stack([auroc_by_arm[arm] for arm in range_arms])
    return {
        "h_range": handling_arms.max(0) - handling_arms.min(0),
        "ah_range": all_arms.max(0) - all_arms.min(0),
        "best_minus_triage": all_arms.max(0) - auroc_by_arm[conventional],
    }


def summarize_draws(
    point_auroc: dict[str, float],
    drawn_auroc: dict[str, np.ndarray],
    range_arms: list[str],
    conventional: str,
) -> dict:
    """Every column of one dataset x endpoint from the full-sample AUROC of each arm and its
    AUROC in each draw: per quantity of `range_quantities` the point estimate, the percentile
    interval, the null reference and the fixed contrast (see the module docstring)."""
    arm_names = list(point_auroc)
    point = range_quantities(
        {name: np.array([value]) for name, value in point_auroc.items()},
        range_arms,
        conventional,
    )
    drawn = range_quantities(drawn_auroc, range_arms, conventional)
    # the same quantities on the deviations from the full sample: no true difference left
    null = range_quantities(
        {name: drawn_auroc[name] - point_auroc[name] for name in arm_names},
        range_arms,
        conventional,
    )
    best_arm = max(arm_names, key=point_auroc.get)
    ends = {
        "h_range": (max(range_arms, key=point_auroc.get), min(range_arms, key=point_auroc.get)),
        "ah_range": (best_arm, min(arm_names, key=point_auroc.get)),
        "best_minus_triage": (best_arm, conventional),
    }

    row = {}
    for key in QUANTITIES:
        observed = float(point[key][0])
        low, high = np.percentile(drawn[key], [2.5, 97.5])
        null_q95 = float(np.percentile(null[key], 95))
        arm_high, arm_low = ends[key]
        contrast_low, contrast_high = np.percentile(
            drawn_auroc[arm_high] - drawn_auroc[arm_low],
            [2.5, 97.5],
        )
        row[key] = observed
        row[f"{key}_lo"] = float(low)
        row[f"{key}_hi"] = float(high)
        row[f"{key}_null_q95"] = null_q95
        row[f"{key}_exceeds_null"] = bool(observed > null_q95)
        row[f"{key}_arm_high"] = arm_high
        row[f"{key}_arm_low"] = arm_low
        row[f"{key}_fixed_contrast_lo"] = float(contrast_low)
        row[f"{key}_fixed_contrast_hi"] = float(contrast_high)
    return row


def bootstrap_ranges(
    scores_by_arm: dict[str, np.ndarray],
    labels: np.ndarray,
    range_arms: list[str],
    conventional: str,
    draws: int,
    seed: int,
) -> dict:
    """The columns of `summarize_draws` from the patients' scores, with the triage and the best
    arm's AUROC.

    `scores_by_arm` holds one score per patient for every arm, all on the same patients in the
    same order, without nulls.
    """
    n_patients = len(labels)
    point_auroc = {
        name: float(auroc_per_draw(scores, labels, np.ones((1, n_patients)))[0])
        for name, scores in scores_by_arm.items()
    }

    rng = np.random.default_rng(seed)
    drawn_blocks = {name: [] for name in scores_by_arm}
    for block_start in range(0, draws, DRAWS_PER_BLOCK):
        n_draws = min(DRAWS_PER_BLOCK, draws - block_start)
        # how often each patient is drawn in each of the n_draws resamples - one set of
        # weights for every arm, which is what pairs them
        weights = rng.multinomial(
            n_patients,
            np.full(n_patients, 1 / n_patients),
            size=n_draws,
        ).astype(float)
        for name, scores in scores_by_arm.items():
            drawn_blocks[name].append(auroc_per_draw(scores, labels, weights))
    drawn_auroc = {name: np.concatenate(blocks) for name, blocks in drawn_blocks.items()}

    best_arm = max(point_auroc, key=point_auroc.get)
    return {
        "draws": draws,
        "triage_auroc": point_auroc[conventional],
        "best_arm": best_arm,
        "best_auroc": point_auroc[best_arm],
        **summarize_draws(point_auroc, drawn_auroc, range_arms, conventional),
    }


def arm_scores(run_dir: Path) -> tuple[pl.DataFrame, int, dict]:
    """One row per patient of `reaching_end` at T_max: the label and one column per arm
    (`aggregation/handling`), with T_max and the run's evaluation block."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    eval_cfg = yaml.safe_load((run_dir / "eval_config.yaml").read_text())["evaluation"]
    if manifest["minimum_observed_slots"] is not None or manifest["missing_score"] != "no_alarm":
        raise SystemExit(f"{run_dir}: not a main run with missing_score no_alarm")
    offsets = manifest["offsets"]
    t_max = offsets[-1]
    window_cfg = {
        **eval_cfg,
        "aggregations": TRAJECTORY_AGGREGATIONS,
        "rolling_window_size": [EXPANDING_LABEL],
    }

    labels_df = pl.read_parquet(manifest["labels"]["path"])
    cohort_path = Path(manifest["cohort"]["path"])
    cohort_cols = pl.scan_parquet(cohort_path).collect_schema().names()
    params = [param for param in required_parameters(EWS) if param in cohort_cols]
    cohort_df = pl.read_parquet(cohort_path, columns=[ID_COL, CLOCK_COL, *params])
    triage_df = triage_windows(
        align(cohort_df, labels_df),
        EWS,
        offsets,
        normalize=True,
        gap_strategy=None,
    )
    del cohort_df
    triage_at_t_max = cohorts(triage_df)["reaching_end"].filter(pl.col(OFFSET_COL) == t_max)
    arms = triage_at_t_max.select(
        ID_COL,
        LABEL_COL,
        *[
            pl.col(VALUE_COL_FMT.format(kind=kind, agg="triage", size=EXPANDING_LABEL)).alias(
                f"triage/{config}"
            )
            for config, kind in (("none", "raw"), ("norm", "norm"))
        ],
    )

    score_cols = {
        "raw": score_col(EWS),
        "norm": score_col(EWS, normalized=True),
    }
    for imputation in dict.fromkeys(imputation for imputation, _ in HANDLINGS.values()):
        (combination,) = [
            combo
            for combo in manifest["combinations"]
            if combo["ews_model"] == EWS
            and combo["mask_id"] == HANDLING_MASK
            and combo["imputation_strategy"] == imputation
            and combo["gap_strategy"] is None
        ]
        (scored_path,) = Path(manifest["cache_dir"], "scored").glob(
            f"*__{combination['scored_hash']}.parquet"
        )
        scored_df = pl.read_parquet(scored_path, columns=[ID_COL, CLOCK_COL, *score_cols.values()])
        windows_df = summarize_windows(align(scored_df, labels_df), score_cols, window_cfg)
        windows_at_t_max = cohorts(windows_df)["reaching_end"].filter(pl.col(OFFSET_COL) == t_max)
        selected = [
            pl.col(VALUE_COL_FMT.format(kind=kind, agg=aggregation, size=EXPANDING_LABEL)).alias(
                f"{aggregation}/{config}"
            )
            for config, (config_imputation, kind) in HANDLINGS.items()
            if config_imputation == imputation
            for aggregation in TRAJECTORY_AGGREGATIONS
        ]
        held = arms.height
        arms = arms.join(windows_at_t_max.select(ID_COL, *selected), on=ID_COL, how="inner")
        if arms.height != held or windows_at_t_max.height != held:
            raise SystemExit(f"{run_dir}: imputation {imputation} covers other patients")
    return arms, t_max, eval_cfg


def stage_b_auroc(run_dir: Path, t_max: int) -> dict[str, float]:
    """The AUROC Stage B wrote for every arm, by `aggregation/handling`."""
    metrics = load_metrics(run_dir / METRICS_FILE).with_columns(
        pl.col(column).fill_null(NA) for column in STRATEGY_COLS
    )
    handling = CONFIGS.filter(pl.col("in_without_gap"))
    arms = metrics.filter(
        (pl.col("cohort") == REACHING_END_COHORT)
        & (pl.col("window") == EXPANDING_LABEL)
        & (pl.col("mask_id") == HANDLING_MASK)
        & (pl.col("ews_model") == EWS)
        & (pl.col(OFFSET_COL) == t_max)
        & pl.col("aggregation").is_in(["triage", *TRAJECTORY_AGGREGATIONS])
    ).join(handling, on=["score_kind", *STRATEGY_COLS], how="inner")
    return {
        f"{row['aggregation']}/{row['config']}": row["auroc"] for row in arms.iter_rows(named=True)
    }


def endpoint_row(run_dir: Path) -> dict:
    arms, t_max, eval_cfg = arm_scores(run_dir)
    labels = arms[LABEL_COL].cast(pl.Float64).to_numpy()
    arm_names = [name for name in arms.columns if name not in (ID_COL, LABEL_COL)]
    # missing_score no_alarm: a patient without a score ranks below every real score
    scores_by_arm = {
        name: arms[name].cast(pl.Float64).fill_null(arms[name].min() - 1).to_numpy()
        for name in arm_names
    }

    expected = stage_b_auroc(run_dir, t_max)
    if set(expected) != set(arm_names):
        raise SystemExit(f"{run_dir}: arms {sorted(arm_names)} vs Stage B {sorted(expected)}")
    for name, scores in scores_by_arm.items():
        recomputed = auroc_per_draw(scores, labels, np.ones((1, len(labels))))[0]
        if abs(recomputed - expected[name]) > 1e-9:
            raise SystemExit(
                f"{run_dir}: AUROC of {name} is {recomputed}, Stage B wrote {expected[name]}"
            )

    boot = bootstrap_settings(eval_cfg)
    return {
        "t_max": t_max,
        "n": len(labels),
        "n_pos": int(labels.sum()),
        "n_arms_h": len(RANGE_ARMS),
        "n_arms_ah": len(arm_names),
        **bootstrap_ranges(
            scores_by_arm,
            labels,
            range_arms=RANGE_ARMS,
            conventional=CONVENTIONAL,
            draws=boot["draws"],
            seed=boot["seed"],
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Paired-bootstrap intervals for the AUROC ranges R_h and R_{a,h} of NEWS",
    )
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, one per dataset (e.g. outputs/runs/nemsis_full_run)",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        required=True,
        help="Endpoint directories to read; a run root without one is skipped",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where the CSV goes (default: outputs/comparisons/<run roots>)",
    )
    args = parser.parse_args()

    rows = []
    for root in args.runs:
        for endpoint in args.endpoints:
            endpoint_dir = pred_util_dir(root) / endpoint
            run_dir = newest_run(endpoint_dir) if endpoint_dir.is_dir() else None
            if run_dir is None:
                continue
            print(f"{root} {endpoint}: {run_dir}", flush=True)
            rows.append(
                {
                    "run_root": str(root),
                    "endpoint": endpoint,
                    "run": str(run_dir),
                    **endpoint_row(run_dir),
                }
            )
            print(rows[-1], flush=True)
    if not rows:
        raise SystemExit(f"None of the endpoints {args.endpoints} has a run under {args.runs}.")

    out_dir = comparison_dir(args.runs, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / OUTPUT_FILE
    pl.DataFrame(rows).write_csv(csv_path)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
