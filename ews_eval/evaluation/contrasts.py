"""
Paired bootstrap for pre-specified contrasts between arms (outputs/paired_bootstrap_plan.md).

The per-arm intervals of `metrics.py` resample each arm's table on its own, so two arms are
read on different patient samples and the interval of their difference is too wide - it
drops the covariance of two scores computed on the same patients. Here the two arms of a
contrast are resampled together: a multinomial over their *joint* table, one cell per
(bucket in A, bucket in B, label), is a patient-level bootstrap in which every drawn patient
brings their score in both arms. Patients in one cell are interchangeable for every rank
metric, so this is exact, and a draw costs the number of cells, not of patients.

Only the `confirmatory` metric is tested (two-sided bootstrap p, Holm per family and EWS);
every other metric `_metrics_from_batch` computes gets the paired difference and its
interval, so a reader can pick the one that answers their question.
"""

import zlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import polars as pl
import scipy.sparse

from ews_eval.cache import parse_strategy
from ews_eval.contract import OFFSET_COL
from ews_eval.data.contract import ID_COL, LABEL_COL
from ews_eval.evaluation.metrics import (
    CI_METRICS,
    DEFAULT_MIN_SAMPLES,
    _metrics_from_batch,
    cohorts,
    min_positives,
    missing_score,
    operating_points,
)
from ews_eval.evaluation.triage import TRIAGE_AGG
from ews_eval.evaluation.windowing import VALUE_COL_FMT

ARM_KEYS = (
    "ews_model",
    "mask_id",
    "imputation_strategy",
    "gap_strategy",
    "score_kind",
    "aggregation",
    "window",
)
# what a family may fix or vary. A family that leaves the EWS out runs once per EWS; one
# that names it (fixed, varied, or on one side) compares rulesets and runs once, as `ACROSS_EWS`
FAMILY_KEYS = (*ARM_KEYS, "offset")
FAMILY_FIELDS = {"name", "fixed", "vary", "levels", "arm_a", "arm_b"}
SIDES = ("arm_a", "arm_b")
ACROSS_EWS = "all"

DEFAULT_CONTRASTS: dict = {
    "draws": 10000,
    "seed": 42,
    "alpha": 0.05,
    "confirmatory": "auprc",
    "families": None,
}
# Draws expected on the far side of zero at Holm's strictest threshold alpha/m - about an
# 18% Monte Carlo error on a p-value right at that threshold.
MIN_FAR_SIDE_DRAWS = 30

OUTPUT_SCHEMA = {
    "family": pl.String,
    "ews_model": pl.String,
    "level": pl.String,
    "contrast": pl.String,
    "metric": pl.String,
    "role": pl.String,
    OFFSET_COL: pl.Int64,
    "arm_a": pl.String,
    "arm_b": pl.String,
    "n": pl.Int64,
    "n_pos": pl.Int64,
    "cells": pl.Int64,
    "value_a": pl.Float64,
    "value_b": pl.Float64,
    "diff": pl.Float64,
    "diff_lo": pl.Float64,
    "diff_hi": pl.Float64,
    "bias": pl.Float64,
    "p": pl.Float64,
    "p_holm": pl.Float64,
    "reject": pl.Boolean,
    "draws": pl.Int64,
    "draws_valid": pl.Int64,
}


@dataclass(frozen=True)
class Arm:
    """One score column of one combination - or of the triage baseline."""

    ews_model: str
    mask_id: str
    imputation_strategy: str | None
    gap_strategy: str | None
    score_kind: str
    aggregation: str
    window: str

    @property
    def is_triage(self) -> bool:
        return self.aggregation == TRIAGE_AGG

    @property
    def combination(self) -> tuple:
        """The Stage A combination (or triage run) whose windows hold this arm."""
        return (self.ews_model, self.mask_id, self.imputation_strategy, self.gap_strategy)

    @property
    def value_col(self) -> str:
        return VALUE_COL_FMT.format(kind=self.score_kind, agg=self.aggregation, size=self.window)

    @property
    def label(self) -> str:
        return (
            f"{self.ews_model}|{self.mask_id}|{self.imputation_strategy or 'none'}|"
            f"{self.gap_strategy or 'none'}|{self.value_col}"
        )


@dataclass(frozen=True)
class Contrast:
    """Arm A minus arm B at one offset: one test of one family."""

    family: str
    ews_model: str
    level: str
    offset: int
    arm_a: Arm
    arm_b: Arm

    @property
    def name(self) -> str:
        return f"{self.arm_a.label} vs {self.arm_b.label}"

    @property
    def pair(self) -> tuple:
        """What the draws depend on - a contrast shared by several families is drawn once."""
        return (self.arm_a, self.arm_b, self.offset)


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize(key: str, value):
    """Config spelling -> the value Stage B carries: "none" strategies become None."""
    if key in ("imputation_strategy", "gap_strategy"):
        return parse_strategy(value)
    if key == "offset":
        if not _is_int(value):
            raise SystemExit(
                f"`evaluation.contrasts`: an offset must be an integer, got {value!r}."
            )
        return value
    return str(value)


def _family(raw, where: str) -> dict:
    if not isinstance(raw, dict):
        raise SystemExit(f"{where} must be a mapping, got {raw!r}.")
    if set(raw) != FAMILY_FIELDS:
        raise SystemExit(
            f"{where} needs exactly the keys {sorted(FAMILY_FIELDS)}, got {sorted(raw)}."
        )
    if not isinstance(raw["name"], str) or not raw["name"]:
        raise SystemExit(f"{where}.name must be a non-empty string.")

    vary = raw["vary"]
    if not (isinstance(vary, list) and len(vary) == 1 and vary[0] in FAMILY_KEYS):
        raise SystemExit(
            f"{where}.vary must be one of {list(FAMILY_KEYS)} in a list, got {vary!r}."
        )
    vary = vary[0]

    parts = {}
    for part in ("fixed", *SIDES):
        block = raw[part]
        if not isinstance(block, dict):
            raise SystemExit(f"{where}.{part} must be a mapping, got {block!r}.")
        unknown = set(block) - set(FAMILY_KEYS)
        if unknown:
            raise SystemExit(
                f"{where}.{part}: unknown keys {sorted(unknown)} (expected {list(FAMILY_KEYS)})."
            )
        parts[part] = {key: _normalize(key, value) for key, value in block.items()}
    if vary in parts["fixed"]:
        raise SystemExit(f"{where}.fixed sets `{vary}`, which the family varies.")
    # a side that sets the varied key keeps its own value - the baseline stays put while
    # the other side varies; with both sides set, nothing would vary
    if all(vary in parts[side] for side in SIDES):
        raise SystemExit(
            f"{where}: both arm_a and arm_b set `{vary}`, so the family varies nothing."
        )
    for side in SIDES:
        if "offset" in parts[side]:
            raise SystemExit(f"{where}.{side}: both arms of a contrast sit at the same offset.")
        clash = set(parts["fixed"]) & set(parts[side])
        if clash:
            raise SystemExit(f"{where}: {sorted(clash)} set in both `fixed` and `{side}`.")
        # the offset included: a family names its T in `fixed`, or varies it. The EWS is
        # the one key a family may leave out - it then runs once per EWS
        missing = set(FAMILY_KEYS) - {vary, "ews_model"} - set(parts["fixed"]) - set(parts[side])
        if missing:
            raise SystemExit(f"{where}: {side} leaves {sorted(missing)} unset.")
    # but once the EWS is named anywhere, both sides need one
    named = [side for side in SIDES if "ews_model" in parts["fixed"] or "ews_model" in parts[side]]
    if named and vary != "ews_model" and len(named) < len(SIDES):
        raise SystemExit(f"{where}: only {named[0]} names an EWS - set `ews_model` for both sides.")

    levels = raw["levels"]
    if not isinstance(levels, list) or not levels:
        raise SystemExit(f"{where}.levels must be a non-empty list, got {levels!r}.")
    if len({_normalize(vary, level) for level in levels}) != len(levels):
        raise SystemExit(f"{where}.levels repeats a level: {levels!r}.")

    # `levels` keeps the config's spelling, which is what the output calls a level
    return {"name": raw["name"], "vary": vary, "levels": levels, **parts}


def contrast_settings(eval_cfg: dict | None) -> dict | None:
    """The `evaluation.contrasts` block, filled in from the defaults and validated.

    None when the eval config has no such block - the contrasts are opt-in.
    """
    block = (eval_cfg or {}).get("contrasts")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise SystemExit(f"`evaluation.contrasts` must be a mapping, got {block!r}.")

    cfg = {**DEFAULT_CONTRASTS, **block}
    unknown = set(cfg) - set(DEFAULT_CONTRASTS)
    if unknown:
        raise SystemExit(
            f"unknown keys in `evaluation.contrasts`: {sorted(unknown)} (expected {sorted(DEFAULT_CONTRASTS)})"
        )
    for key in ("draws", "seed"):
        if not _is_int(cfg[key]):
            raise SystemExit(f"`evaluation.contrasts.{key}` must be an integer, got {cfg[key]!r}.")
    if cfg["draws"] < 2:
        raise SystemExit(f"`evaluation.contrasts.draws` must be at least 2, got {cfg['draws']}.")
    alpha = cfg["alpha"]
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        raise SystemExit(f"`evaluation.contrasts.alpha` must be a number in (0, 1), got {alpha!r}.")
    if cfg["confirmatory"] not in CI_METRICS:
        raise SystemExit(
            f"`evaluation.contrasts.confirmatory` must be one of {list(CI_METRICS)}, got {cfg['confirmatory']!r}."
        )
    if missing_score(eval_cfg) != "no_alarm":
        # under "drop" every column has its own population - there is nothing to pair
        raise SystemExit("`evaluation.contrasts` needs `evaluation.missing_score: no_alarm`.")

    families = cfg["families"]
    if not isinstance(families, list) or not families:
        raise SystemExit("`evaluation.contrasts.families` must be a non-empty list.")
    cfg["families"] = [
        _family(raw, f"`evaluation.contrasts.families[{index}]`")
        for index, raw in enumerate(families)
    ]
    names = [family["name"] for family in cfg["families"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"`evaluation.contrasts.families`: duplicate names in {names}.")

    # Holm's strictest threshold is alpha/m; the draws must resolve it
    for family in cfg["families"]:
        n_tests = len(family["levels"])
        needed = int(np.ceil(MIN_FAR_SIDE_DRAWS * 2 * n_tests / cfg["alpha"]))
        if cfg["draws"] < needed:
            raise SystemExit(
                f"`evaluation.contrasts.draws` = {cfg['draws']} is too few for family "
                f"{family['name']!r} (m = {n_tests}, alpha = {cfg['alpha']}): need at least {needed}."
            )
    return cfg


def _arm(spec: dict, where: str) -> Arm:
    if spec["mask_id"] != "none":
        # every other mask changes the patients or blanks the data under test; only the
        # unmasked arms share their patients with the triage baseline
        raise SystemExit(f"{where}: contrasts use mask `none` only, got {spec['mask_id']!r}.")
    if spec["aggregation"] == TRIAGE_AGG and spec["imputation_strategy"] is not None:
        # the triage is scored from the first values themselves - there is no imputation
        # step, so a config that names one has misread what the arm is
        raise SystemExit(
            f"{where}: a triage arm has no imputation - set `imputation_strategy: none` on its side, "
            f"got {spec['imputation_strategy']!r}."
        )
    return Arm(**{key: spec[key] for key in ARM_KEYS})


def _across_ews(family: dict) -> bool:
    """Whether the family compares rulesets - it names the EWS somewhere - or runs per EWS."""
    return family["vary"] == "ews_model" or any(
        "ews_model" in family[part] for part in ("fixed", *SIDES)
    )


def expand_contrasts(cfg: dict, ews_models: list[str], offsets: list[int]) -> list[Contrast]:
    """Every family as its `arm_a - arm_b` contrasts, one set per EWS - or a single set,
    labelled `ACROSS_EWS`, for a family that compares the rulesets themselves.

    The tests sit at the family's `offset` - fixed, or one per level when the family varies
    it - in `reaching_end`, the one cohort with the same patients at every offset.
    """
    out: list[Contrast] = []
    for family in cfg["families"]:
        vary = family["vary"]
        values = [_normalize(vary, level) for level in family["levels"]]
        tested = values if vary == "offset" else [family["fixed"]["offset"]]
        if set(tested) - set(offsets):
            raise SystemExit(
                f"family {family['name']!r}: T = {sorted(set(tested) - set(offsets))} is not an "
                f"offset of the run {offsets}."
            )
        across = _across_ews(family)
        for ews in [ACROSS_EWS] if across else ews_models:
            for level, value in zip(family["levels"], values):
                spec = {**({} if across else {"ews_model": ews}), **family["fixed"], vary: value}
                where = f"family {family['name']!r}, {ews}, level {level!r}"
                # a side's own keys come last, so a side that sets the varied key keeps it
                out.append(
                    Contrast(
                        family=family["name"],
                        ews_model=ews,
                        level=str(level),
                        offset=spec["offset"],
                        arm_a=_arm({**spec, **family["arm_a"]}, where),
                        arm_b=_arm({**spec, **family["arm_b"]}, where),
                    )
                )
    return out


def missing_arms(contrasts: list[Contrast], columns: dict[tuple, set[str]]) -> list[Arm]:
    """Check that every arm the config asks for is actually produced by the run, and return the
    missing ones.
    Two types of missing arm are possible: combionation is missing, or the combination is present but the value column is not (e.g. aggregation was not computed).

    Parameters:
        contrasts: the contrasts the config asks for
        columns: the value columns each combination's windows will carry, the triage runs' included
    """
    arms = {contrast.arm_a for contrast in contrasts} | {
        contrast.arm_b for contrast in contrasts
    }  # union of the arms
    return sorted(
        (arm for arm in arms if arm.value_col not in columns.get(arm.combination, set())),
        key=lambda arm: arm.label,
    )


# --------------------------------------------------------------------------------------
# collecting the arms
# --------------------------------------------------------------------------------------
class ArmStore:
    """The `reaching_end` values of the arms the contrasts read, aligned row for row.

    Stage B builds each combination's windows and then drops them; this keeps the columns a
    contrast needs as float64 in (patient, offset) order - float32 would merge distinct
    values of a continuous aggregation (`meanmax`, `ewm`) into ties, and the arm would no
    longer be the one Stage B's metrics describe. The first arm fixes the rows, and every
    later arm must land on exactly the same ones - the pairing depends on it.
    """

    def __init__(self, contrasts: Iterable[Contrast]):
        contrasts = list(contrasts)
        self.arms = {contrast.arm_a for contrast in contrasts} | {
            contrast.arm_b for contrast in contrasts
        }
        self.offsets = sorted({contrast.offset for contrast in contrasts})
        self.keys: dict[str, np.ndarray] | None = None
        self.values: dict[Arm, np.ndarray] = {}
        self.tables: dict[tuple, "JointTable"] = {}

    def arms_for(self, combination: tuple, triage: bool) -> list[Arm]:
        return sorted(
            (
                arm
                for arm in self.arms
                if arm.combination == combination and arm.is_triage == triage
            ),
            key=lambda arm: arm.label,
        )

    def add(self, windows_df: pl.DataFrame, arms: list[Arm]) -> None:
        """
        Get only the EWS results for the arms of interest, this way we dont have to keep all the windows in memory.
        And check that the rows are the same for all arms, otherwise we cannot pair them.
        """
        if not arms:
            return
        frame = (
            cohorts(windows_df)["reaching_end"]
            .filter(pl.col(OFFSET_COL).is_in(self.offsets))
            .sort([ID_COL, OFFSET_COL])
        )
        keys = {col: frame[col].to_numpy() for col in (ID_COL, OFFSET_COL, LABEL_COL)}
        if self.keys is None:
            self.keys = keys  # the first arm fixes the rows, and every later arm must land on exactly the same ones
        elif not all(np.array_equal(keys[col], self.keys[col]) for col in keys):
            held = len(self.keys[ID_COL])
            raise SystemExit(
                f"contrasts: {arms[0].label} covers other (patient, offset) rows than the arms "
                f"before it ({len(keys[ID_COL]):,} vs {held:,} in reaching_end) - nothing to pair."
            )
        for arm in arms:
            self.values[arm] = frame[arm.value_col].cast(pl.Float64).to_numpy()

    def table(self, contrast: Contrast) -> "JointTable":
        """The joint table of the contrast's pair at its offset, built on first use and kept:
        it is compact, and `point_estimates` and `run_contrasts` both read it."""
        if contrast.pair not in self.tables:
            at_offset = self.keys[OFFSET_COL] == contrast.offset
            self.tables[contrast.pair] = joint_table(
                self.values[contrast.arm_a][at_offset],
                self.values[contrast.arm_b][at_offset],
                self.keys[LABEL_COL][at_offset],
            )
        return self.tables[contrast.pair]


# --------------------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------------------
def buckets(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Bucket index per patient, 0 = highest score; NaN (no score) is the last bucket.

    Ties share a bucket and so form one threshold step, and the no-score bucket is alarmed
    only by the last threshold - the order `_contingency` builds under `no_alarm`.

    Returns:
        A tuple of (bucket indices, number of buckets).

    Example:
        buckets([3, 7, NaN, 3, 5]) -> ([2, 0, 3, 2, 1], 4)
    """
    has_score = ~np.isnan(scores)
    # every distinct score once, highest first: its position is its bucket
    distinct_scores = np.unique(scores[has_score])[::-1]
    no_score_bucket = len(
        distinct_scores
    )  # the last bucket is for patients with no score, which are alarmed only by the last threshold
    bucket_of_patient = np.full(len(scores), no_score_bucket, dtype=np.int64)
    # searchsorted needs ascending order, so both sides are negated
    bucket_of_patient[has_score] = np.searchsorted(-distinct_scores, -scores[has_score])
    return bucket_of_patient, no_score_bucket + 1


@dataclass(eq=False)
class JointTable:
    """The joint table of two arms: one row per occupied cell (bucket in A, bucket in B,
    label) and the number of patients in it.

    Compact on purpose - an arm's own table is the sum of the cells over its bucket column, so
    no cells x buckets matrix is ever held. For a continuous aggregation (`ewm`, `meanmax`)
    the joint table has almost one cell per patient and nearly as many buckets; as a dense
    matrix that was ~70 GB for one NEMSIS pair.
    """

    counts: np.ndarray  # patients per cell
    label: np.ndarray  # 1.0 for a positive cell, 0.0 for a negative one
    bucket_a: np.ndarray  # the cell's bucket in arm A
    bucket_b: np.ndarray  # the cell's bucket in arm B
    n_buckets_a: int
    n_buckets_b: int


def joint_table(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray) -> JointTable:
    """The cells of two arms' scores on the same patients, see `JointTable`."""
    bucket_a, n_buckets_a = buckets(scores_a)
    bucket_b, n_buckets_b = buckets(scores_b)
    # one id per (bucket in A, bucket in B, label) - the cells of the joint table - and how
    # many patients fall in each
    cell_ids, cell_counts = np.unique(
        (bucket_a * n_buckets_b + bucket_b) * 2 + labels.astype(np.int64),
        return_counts=True,
    )
    return JointTable(
        counts=cell_counts.astype(float),
        label=(cell_ids % 2).astype(float),  # odd = positive, even = negative
        # the id without its label bit is bucket_a * n_buckets_b + bucket_b: quotient and
        # remainder give the two buckets back
        bucket_a=cell_ids // 2 // n_buckets_b,
        bucket_b=cell_ids // 2 % n_buckets_b,
        n_buckets_a=n_buckets_a,
        n_buckets_b=n_buckets_b,
    )


def bucket_counts(
    cell_counts: np.ndarray,
    cell_label: np.ndarray,
    cell_bucket: np.ndarray,
    n_buckets: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Positives and negatives per bucket of one arm, for draws x cells counts.

    Every cell lies in exactly one of the arm's buckets, so the cells x buckets indicator has
    one entry per row: as a sparse matrix the sum over the cells is one sparse product, linear
    in the cells instead of cells x buckets.
    """
    n_cells = len(cell_bucket)
    indicator = scipy.sparse.csr_matrix(
        (np.ones(n_cells), (np.arange(n_cells), cell_bucket)),
        shape=(n_cells, n_buckets),
    )
    # (buckets x cells) @ (cells x draws), transposed back to draws x buckets
    positives = np.ascontiguousarray((indicator.T @ (cell_counts * cell_label).T).T)
    negatives = np.ascontiguousarray((indicator.T @ (cell_counts * (1 - cell_label)).T).T)
    return positives, negatives


def _arm_metrics(
    cell_counts: np.ndarray,
    cell_label: np.ndarray,
    cell_bucket: np.ndarray,
    n_buckets: int,
    metric_settings: dict,
) -> dict:
    """Every batch metric of one arm, for draws x cells counts of the joint table."""
    positives, negatives = bucket_counts(cell_counts, cell_label, cell_bucket, n_buckets)
    return _metrics_from_batch(positives, negatives, **metric_settings)


def bootstrap_table(
    table: JointTable,
    metrics: list[str],
    draws: int,
    rng: np.random.Generator,
    fixed_spec: float,
    fixed_sens: float,
    p_t: float,
    min_pos: int,
) -> dict:
    """Point estimates and paired draws of A - B on a joint table, per metric.

    Returns n, n_pos, cells, and per metric `value_a`, `value_b`, `diff`, `diff_lo`,
    `diff_hi`, `bias`, `p`, `draws_valid` - all None when the stratum fails the gate
    Stage B applies (`min_samples`, `min_positives`, both classes present). `p` counts the
    observed sample as one more draw on each side (Davison & Hinkley 1997), so it is never
    0: when no valid draw falls on the far side of zero it is 2 / (draws_valid + 1), the
    smallest value the draws resolve. With `draws=0` only the point estimates are filled.
    """
    n_patients = int(table.counts.sum())
    n_positives = int((table.counts * table.label).sum())
    out = {
        "n": n_patients,
        "n_pos": n_positives,
        "cells": None,
        **{
            metric: dict.fromkeys(
                ("value_a", "value_b", "diff", "diff_lo", "diff_hi", "bias", "p", "draws_valid")
            )
            for metric in metrics
        },
    }
    if n_patients < DEFAULT_MIN_SAMPLES or n_positives < min_pos or n_positives == n_patients:
        return out
    out["cells"] = len(table.counts)

    metric_settings = {
        "fixed_spec": fixed_spec,
        "fixed_sens": fixed_sens,
        "p_t": p_t,
        "min_pos": min_pos,
    }

    def both_arms(cell_counts: np.ndarray) -> tuple[dict, dict]:
        return (
            _arm_metrics(
                cell_counts,
                table.label,
                table.bucket_a,
                table.n_buckets_a,
                metric_settings,
            ),
            _arm_metrics(
                cell_counts,
                table.label,
                table.bucket_b,
                table.n_buckets_b,
                metric_settings,
            ),
        )

    # the observed table, as a batch of one draw (the full sample)
    observed_a, observed_b = both_arms(table.counts[None, :])
    # each draw resamples the patients: how many land in each cell
    drawn_a, drawn_b = both_arms(
        rng.multinomial(n_patients, table.counts / n_patients, size=draws).astype(float)
    )

    for metric in metrics:
        value_a = float(observed_a[metric][0])
        value_b = float(observed_b[metric][0])
        draw_diffs = drawn_a[metric] - drawn_b[metric]
        draw_diffs = draw_diffs[np.isfinite(draw_diffs)]
        result = out[metric]
        # -inf: the operating point does not exist in this table, as null in Stage B
        result["value_a"] = value_a if np.isfinite(value_a) else None
        result["value_b"] = value_b if np.isfinite(value_b) else None
        result["draws_valid"] = int(draw_diffs.size)
        if result["value_a"] is None or result["value_b"] is None or not draw_diffs.size:
            continue
        observed_diff = value_a - value_b # the observed difference in the full sample, point estimate
        ci_low, ci_high = np.percentile(draw_diffs, [2.5, 97.5])
        # +1 in numerator and denominator: the observed sample counts as a draw on each side
        share_at_or_below_zero = (1 + (draw_diffs <= 0).sum()) / (draw_diffs.size + 1)
        share_at_or_above_zero = (1 + (draw_diffs >= 0).sum()) / (draw_diffs.size + 1)
        result.update(
            diff=observed_diff, 
            diff_lo=float(ci_low),
            diff_hi=float(ci_high),
            bias=float(draw_diffs.mean() - observed_diff),
            p=float(min(1.0, 2 * min(share_at_or_below_zero, share_at_or_above_zero))),
        )
    return out


def paired_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    labels: np.ndarray,
    metrics: list[str],
    draws: int,
    rng: np.random.Generator,
    fixed_spec: float,
    fixed_sens: float,
    p_t: float,
    min_pos: int,
) -> dict:
    """`bootstrap_table` on the joint table of two arms' scores - see there."""
    return bootstrap_table(
        joint_table(scores_a, scores_b, labels),
        metrics,
        draws,
        rng,
        fixed_spec,
        fixed_sens,
        p_t,
        min_pos,
    )


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values: p_adj(i) = max over j <= i of min(1, (m - j + 1) p_(j)).

    `p_adj <= alpha` is exactly the step-down rejection: the i-th smallest p against
    alpha / (m - i + 1), stopping at the first that fails.
    """
    p_values = np.asarray(p_values, dtype=float)
    n_tests = len(p_values)
    # positions of the sorted p-values in the original array, stable to keep the order of equal p-values
    sort_order = np.argsort(p_values, kind="stable")
    # the smallest p times n_tests, the next times n_tests - 1, ..., capped at 1
    multiplied = np.minimum(1.0, (n_tests - np.arange(n_tests)) * p_values[sort_order])
    # running maximum: a larger raw p never ends up with a smaller adjusted one
    adjusted_sorted = np.maximum.accumulate(multiplied)
    adjusted = np.empty(n_tests)
    # back to the original order, so the caller can assign them to the tests that produced the p-values
    adjusted[sort_order] = adjusted_sorted
    return adjusted


def seed_for(contrast: Contrast, seed: int) -> np.random.Generator:
    """One stream per pair of arms and offset: adding or reordering contrasts leaves the
    others' draws alone, and a contrast shared by several families draws the same."""
    pair_id = f"{contrast.name} @ {contrast.offset}"
    return np.random.default_rng([seed, zlib.crc32(pair_id.encode())])


def _metric_plan(cfg: dict, eval_cfg: dict) -> tuple[list[str], dict]:
    """The metrics a contrast reports - the tested one first, then every other one the batch
    engine computes anyway - and the settings `bootstrap_table` scores them with."""
    fixed_spec, fixed_sens, p_t = operating_points(eval_cfg)
    metrics = [
        cfg["confirmatory"],
        *(metric for metric in CI_METRICS if metric != cfg["confirmatory"]),
    ]
    settings = {
        "fixed_spec": fixed_spec,
        "fixed_sens": fixed_sens,
        "p_t": p_t,
        "min_pos": min_positives(eval_cfg),
    }
    return metrics, settings


def run_contrasts(
    arm_store: ArmStore, contrasts: list[Contrast], cfg: dict, eval_cfg: dict
) -> pl.DataFrame:
    """Every contrast x metric as a row of `OUTPUT_SCHEMA`, Holm applied to the tests."""
    metrics, settings = _metric_plan(cfg, eval_cfg)
    if arm_store.keys is None:
        raise SystemExit("contrasts: no arm was collected - nothing to compare.")
    uncollected = sorted(arm.label for arm in arm_store.arms if arm not in arm_store.values)
    if uncollected:
        raise SystemExit(f"contrasts: arms without windows (skipped by Stage B?): {uncollected}")

    drawn: dict[tuple, dict] = {}
    rows = []
    for contrast in contrasts:
        if contrast.pair not in drawn:
            drawn[contrast.pair] = bootstrap_table(
                arm_store.table(contrast),
                metrics,
                cfg["draws"],
                seed_for(contrast, cfg["seed"]),
                **settings,
            )
            # the cell count is what a pair costs - a continuous arm would show up here
            print(
                f"  T={contrast.offset:>3} {contrast.name}: {drawn[contrast.pair]['cells'] or 0:,} cells"
            )
        result = drawn[contrast.pair]
        for metric in metrics:
            confirmatory = metric == cfg["confirmatory"]
            rows.append(
                {
                    "family": contrast.family,
                    "ews_model": contrast.ews_model,
                    "level": contrast.level,
                    "contrast": contrast.name,
                    "metric": metric,
                    "role": "confirmatory" if confirmatory else "secondary",
                    OFFSET_COL: contrast.offset,
                    "arm_a": contrast.arm_a.label,
                    "arm_b": contrast.arm_b.label,
                    "n": result["n"],
                    "n_pos": result["n_pos"],
                    "cells": result["cells"],
                    **{key: value for key, value in result[metric].items() if key != "p"},
                    # only the confirmatory tests carry a p-value
                    "p": result[metric]["p"] if confirmatory else None,
                    "p_holm": None,
                    "reject": None,
                    "draws": cfg["draws"],
                }
            )

    # Holm per family and EWS, over the tests that passed the gate
    groups: dict[tuple, list[int]] = {}
    planned: dict[tuple, int] = {}
    for row_index, row in enumerate(rows):
        if row["role"] != "confirmatory":
            continue
        family_and_ews = (row["family"], row["ews_model"])
        planned[family_and_ews] = planned.get(family_and_ews, 0) + 1
        if row["p"] is not None:
            groups.setdefault(family_and_ews, []).append(row_index)
    # a test without a result shrinks its family's m - say so, it changes every other test's
    # Holm threshold in that family
    for (family, ews_model), n_planned in planned.items():
        n_tested = len(groups.get((family, ews_model), []))
        if n_tested < n_planned:
            print(
                f"  warning: {family} / {ews_model} - {n_planned - n_tested} of {n_planned} tests "
                f"have no result (below min_positives, or the metric is undefined), "
                f"Holm runs over {n_tested}"
            )
    for members in groups.values():
        adjusted = holm([rows[row_index]["p"] for row_index in members])
        for row_index, p_adj in zip(members, adjusted):
            rows[row_index]["p_holm"] = float(p_adj)
            rows[row_index]["reject"] = bool(p_adj <= cfg["alpha"])  # actual significance check

    return pl.DataFrame(rows, schema=OUTPUT_SCHEMA)


def point_estimates(
    arm_store: ArmStore, contrasts: list[Contrast], cfg: dict, eval_cfg: dict
) -> pl.DataFrame:
    """The undrawn value of both arms of every contrast x metric - what `run_contrasts`
    reports as `value_a`/`value_b`, without the bootstrap.

    Cheap, so Stage B can hold these against its metrics with `check_point_estimates`
    before spending hours on the draws.
    """
    metrics, settings = _metric_plan(cfg, eval_cfg)
    observed: dict[tuple, dict] = {}
    rows = []
    for contrast in contrasts:
        if contrast.pair not in observed:
            # zero draws: only the observed table is evaluated, so the generator is unused
            observed[contrast.pair] = bootstrap_table(
                arm_store.table(contrast),
                metrics,
                0,
                np.random.default_rng(),
                **settings,
            )
        for metric in metrics:
            rows.append(
                {
                    "contrast": contrast.name,
                    OFFSET_COL: contrast.offset,
                    "metric": metric,
                    "value_a": observed[contrast.pair][metric]["value_a"],
                    "value_b": observed[contrast.pair][metric]["value_b"],
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "contrast": pl.String,
            OFFSET_COL: OUTPUT_SCHEMA[OFFSET_COL],
            "metric": pl.String,
            "value_a": pl.Float64,
            "value_b": pl.Float64,
        },
    )


def check_point_estimates(
    contrasts: list[Contrast],
    contrasts_df: pl.DataFrame,
    metrics_df: pl.DataFrame,
    tol: float = 1e-9,
) -> int:
    """Every arm's undrawn value must be the one `get_metrics` reported in `reaching_end`.

    Returns the number of values compared; raises on the first mismatch. Two independent
    paths to the same number - a mismatch means the arms were not aligned as assumed.
    """
    reported = {
        (
            metric_row["ews_model"],
            metric_row["mask_id"],
            metric_row["imputation_strategy"],
            metric_row["gap_strategy"],
            metric_row["value_col"],
            metric_row[OFFSET_COL],
        ): metric_row
        for metric_row in metrics_df.filter(pl.col("cohort") == "reaching_end").iter_rows(
            named=True
        )
    }
    rows = {
        (contrast_row["contrast"], contrast_row[OFFSET_COL], contrast_row["metric"]): contrast_row
        for contrast_row in contrasts_df.iter_rows(named=True)
    }
    metrics = contrasts_df["metric"].unique().to_list()
    checked = 0
    for contrast, metric in ((contrast, metric) for contrast in contrasts for metric in metrics):
        row = rows[(contrast.name, contrast.offset, metric)]
        for arm, got in ((contrast.arm_a, row["value_a"]), (contrast.arm_b, row["value_b"])):
            key = (*arm.combination, arm.value_col, contrast.offset)
            if key not in reported:
                raise RuntimeError(
                    f"contrasts: no Stage B metrics row for {arm.label} at T={contrast.offset}"
                )
            want = reported[key][metric]
            if (want is None) != (got is None) or (want is not None and abs(want - got) > tol):
                raise RuntimeError(
                    f"contrasts: {metric} of {arm.label} at T={contrast.offset} is "
                    f"{got} here but {want} in Stage B's metrics"
                )
            checked += 1
    return checked
