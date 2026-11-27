import numpy as np
import polars as pl
from scipy.special import digamma

from ews_eval.contract import OFFSET_COL
from ews_eval.data.contract import ID_COL, LABEL_COL
from ews_eval.evaluation.windowing import EXPANDING_LABEL, parse_value_col

# Defaults for everything the eval config's `evaluation` block may override.
DEFAULT_MIN_SAMPLES = 10
DEFAULT_MIN_POSITIVES = 100
DEFAULT_FIXED_SPECIFICITY = 0.95
DEFAULT_FIXED_SENSITIVITY = 0.90
# The risk at which acting and not acting are equally attractive. It is also the exchange
# rate between the two errors: at 0.002 one true case is worth (1-p)/p = 499 false alarms.
# Only values below a score's `pt_max` are worth reading - above that no cutoff beats
# doing nothing at all.
DEFAULT_THRESHOLD_PROBABILITY = 0.002
DEFAULT_BOOTSTRAP: dict = {
    "enabled": False,
    "draws": 1000,
    "scope": "summary",
    "seed": 42,
    "max_support": 512,
}
BOOTSTRAP_SCOPES = ("summary", "all")
# What a window without a score counts as. "no_alarm" keeps the patient and ranks it below
# every real score - no score, no alert - so every value column is evaluated on the same
# patients. "drop" leaves it out: the score's performance among the patients it covers,
# on a population that differs per column.
DEFAULT_MISSING_SCORE = "no_alarm"
MISSING_SCORE_MODES = ("no_alarm", "drop")

METRIC_COLS = [
    "cohort",
    OFFSET_COL,
    "value_col",
    "score_kind",
    "aggregation",
    "window",
    "n_cohort",
    "n",
    "coverage",
    "n_pos",
    "prevalence",
    "auprc",
    "auprc_lift",
    "net_benefit",
    "net_benefit_std",
    "net_benefit_all",
    "nb_threshold",
    "pt_max",
    "pt_max_lift",
    "spec_at_fixed_sens",
    "ppv_at_fixed_sens",
    "thresh_at_fixed_sens",
    "sens_at_fixed_spec",
    "ppv_at_fixed_spec",
    "thresh_at_fixed_spec",
    "auroc",
]

# Metrics the bootstrap brackets. The `ppv_at_*`, `thresh_at_*`, `nb_threshold` and
# `net_benefit_all` columns ride along as context for their operating point rather than as
# quantities to put an interval on.
CI_METRICS = (
    "auprc",
    "auprc_lift",
    "net_benefit_std",
    "pt_max",
    "pt_max_lift",
    "spec_at_fixed_sens",
    "sens_at_fixed_spec",
    "auroc",
)
CI_COLS = [f"{metric}_{bound}" for metric in CI_METRICS for bound in ("lo", "hi")]

_VALUE = "_value"
_BIN_SCORE = "_s"


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
def operating_points(eval_cfg: dict | None) -> tuple[float, float, float]:
    """`(fixed_specificity, fixed_sensitivity, threshold_probability)`.

    All three live in `evaluation.operating_points` rather than behind a CLI flag, so a run
    stays reproducible from the eval config Stage B copies into the run directory.
    """
    cfg = (eval_cfg or {}).get("operating_points") or {}
    spec = cfg.get("fixed_specificity", DEFAULT_FIXED_SPECIFICITY)
    sens = cfg.get("fixed_sensitivity", DEFAULT_FIXED_SENSITIVITY)
    p_t = cfg.get("threshold_probability", DEFAULT_THRESHOLD_PROBABILITY)
    for key, value in (("fixed_specificity", spec), ("fixed_sensitivity", sens),
                       ("threshold_probability", p_t)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < 1:
            raise SystemExit(
                f"`evaluation.operating_points.{key}` must be a number in (0, 1), got {value!r}."
            )
    return float(spec), float(sens), float(p_t)


def bootstrap_settings(eval_cfg: dict | None) -> dict:
    """The `evaluation.bootstrap` block, filled in from the defaults and validated."""
    cfg = {**DEFAULT_BOOTSTRAP, **((eval_cfg or {}).get("bootstrap") or {})}

    unknown = set(cfg) - set(DEFAULT_BOOTSTRAP)
    if unknown:
        raise SystemExit(
            f"unknown keys in `evaluation.bootstrap`: {sorted(unknown)} "
            f"(expected {sorted(DEFAULT_BOOTSTRAP)})"
        )
    if not isinstance(cfg["enabled"], bool):
        raise SystemExit(f"`evaluation.bootstrap.enabled` must be true or false, got {cfg['enabled']!r}.")
    if cfg["scope"] not in BOOTSTRAP_SCOPES:
        raise SystemExit(
            f"`evaluation.bootstrap.scope` must be one of {list(BOOTSTRAP_SCOPES)}, got {cfg['scope']!r}."
        )
    for key in ("draws", "seed", "max_support"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool):
            raise SystemExit(f"`evaluation.bootstrap.{key}` must be an integer, got {cfg[key]!r}.")
    if cfg["draws"] < 2:
        raise SystemExit(f"`evaluation.bootstrap.draws` must be at least 2, got {cfg['draws']}.")
    if cfg["max_support"] < 2:
        raise SystemExit(f"`evaluation.bootstrap.max_support` must be at least 2, got {cfg['max_support']}.")
    return cfg


def min_positives(eval_cfg: dict | None) -> int:
    """`evaluation.min_positives` - the gate that actually binds at these prevalences.

    `min_samples` gates on `n`, which at a prevalence of 0.0013 is never the constraint:
    a stratum can hold half a million rows and a single positive, and every rank-based
    metric computed from it is noise.
    """
    value = (eval_cfg or {}).get("min_positives", DEFAULT_MIN_POSITIVES)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise SystemExit(f"`evaluation.min_positives` must be a positive integer, got {value!r}.")
    return value


def missing_score(eval_cfg: dict | None) -> str:
    """`evaluation.missing_score` - see `MISSING_SCORE_MODES`."""
    value = (eval_cfg or {}).get("missing_score", DEFAULT_MISSING_SCORE)
    if value not in MISSING_SCORE_MODES:
        raise SystemExit(
            f"`evaluation.missing_score` must be one of {list(MISSING_SCORE_MODES)}, got {value!r}."
        )
    return value


# --------------------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------------------
def _interpolated_precision_sum(
    positives: np.ndarray,
    negatives: np.ndarray,
    tp_before: np.ndarray,
    fp_before: np.ndarray,
) -> np.ndarray:
    """Per threshold (tie group), the summed precision of its positives under Davis &
    Goadrich (2006) interpolation; AUPRC = the sum over all thresholds / total positives.

    A tie group's positives and negatives enter the ranking together, so its k-th positive
    is read at TP = tp_before + k, FP = fp_before + k * negatives / positives - the
    negatives spread evenly over the group - instead of at the group's end, as sklearn's
    `average_precision_score` does. The step penalises a score with many ties (an integer
    EWS) against an almost continuous one (a mean); the interpolation does not, and without
    ties both are the same.

    The sum over k = 1..m of (a + k) / (c + k * slope), with a = tp_before,
    c = tp_before + fp_before, slope = 1 + negatives / positives and m = positives, has a
    closed form: (m + (a - c / slope) * (digamma(c / slope + m + 1) - digamma(c / slope + 1)))
    / slope - the digamma difference is the harmonic sum of 1 / (c / slope + k). Elementwise,
    so it serves one table and a batch of bootstrap tables alike.
    """
    has_positives = positives > 0
    # a group without positives adds nothing; 1 in the denominator only avoids 0 / 0
    slope = 1.0 + negatives / np.where(has_positives, positives, 1.0)
    shift = (tp_before + fp_before) / slope
    summed = (
        positives
        + (tp_before - shift) * (digamma(shift + positives + 1.0) - digamma(shift + 1.0))
    ) / slope
    return np.where(has_positives, summed, 0.0)


def _contingency(windows_df: pl.DataFrame, col: str, missing: str = DEFAULT_MISSING_SCORE) -> pl.DataFrame:
    """(offset, value) -> n, positives, negatives; highest score first.

    Descending because both metrics walk the thresholds from "only the very worst score
    counts as an alarm" downwards. Under `missing="no_alarm"` the windows without a score
    form one bucket with a null value *after* the lowest real score: they are alarmed only
    by the last threshold, the one that alarms everyone. A threshold that lands in that
    bucket reads as null, since no real cutoff reaches it.
    """
    frame = windows_df.select([OFFSET_COL, LABEL_COL, pl.col(col).alias(_VALUE)])
    if missing == "drop":
        frame = frame.drop_nulls(_VALUE)
    return (
        frame
        .group_by([OFFSET_COL, _VALUE]) # group by offset and score value to get the contingency table for each threshold
        .agg(n=pl.len(), p=pl.col(LABEL_COL).sum()) # all and positives
        .with_columns(q=pl.col("n") - pl.col("p")) # negatives
        .sort([OFFSET_COL, _VALUE], descending=[False, True], nulls_last=True)
    )


def _bin_support(tbl: pl.DataFrame, max_support: int) -> pl.DataFrame:
    """Collapse each offset's real scores to at most `max_support` weighted points.

    Only the *fit* and the *resampling* use this. Rank-based metrics and the Brier score
    itself are always evaluated on the full table, so binning never touches a point
    estimate - it only bounds the cost of the iterative parts, which would otherwise be
    driven by the millions of distinct values a `mean` or `ewm` aggregation produces.

    The no-score bucket of `no_alarm` stays a bin of its own after the last real one: no
    real cutoff alarms it, so it must not share a bin with the lowest real scores.
    """
    return (
        tbl.with_columns(
            # `_contingency` sorts the null bucket last, so the real scores hold ranks
            # 0 .. _size - 1; `count` leaves the null out of `_size`
            _rank=pl.int_range(pl.len()).over(OFFSET_COL),
            _size=pl.col(_VALUE).count().over(OFFSET_COL),
        )
        .with_columns(
            _bin=pl.when(pl.col(_VALUE).is_null())
            .then(pl.lit(max_support))  # after every real bin, which run up to max_support - 1
            .when(pl.col("_size") > max_support)
            .then(pl.col("_rank") * max_support // pl.col("_size"))
            .otherwise(pl.col("_rank"))
        )
        .group_by([OFFSET_COL, "_bin"])
        .agg(
            # the bin's count-weighted mean score stands in for its members
            **{_BIN_SCORE: (pl.col(_VALUE) * pl.col("n")).sum() / pl.col("n").sum()},
            p=pl.col("p").sum(),
            q=pl.col("q").sum(),
        )
        .sort([OFFSET_COL, "_bin"])
    )


def _metrics_from_batch(
    p: np.ndarray,
    q: np.ndarray,
    fixed_spec: float,
    fixed_sens: float,
    p_t: float,
    min_pos: int,
) -> dict[str, np.ndarray]:
    """Every CI metric for a batch of contingency tables sharing one support.

    Parameters:
        p: (batch, support) counts of positives at each threshold.
        q: (batch, support) counts of negatives at each threshold.
        fixed_spec: the specificity at which to read the sensitivity.
        fixed_sens: the sensitivity at which to read the specificity.
        p_t: the risk at which acting and not acting are equally attractive. It is also
            the exchange rate between the two errors: at 0.002 one true case is worth
            (1-p)/p = 499 false alarms.
        min_pos: only thresholds that alarm at least this many positives are eligible for
            the decision curve and `pt_max`.
    """
    cum_tp = p.cumsum(1)
    cum_fp = q.cumsum(1)
    cum_n = cum_tp + cum_fp
    total_pos = np.maximum(p.sum(1, keepdims=True), 1.0)
    total_neg = np.maximum(q.sum(1, keepdims=True), 1.0)
    total = total_pos + total_neg

    prevalence = total_pos[:, 0] / total[:, 0]

    # Mann-Whitney U with the 0.5 tie term, over the count of negatives ranked below
    auroc_b = (p * ((total_neg - cum_fp) + 0.5 * q)).sum(1) / (total_pos[:, 0] * total_neg[:, 0])

    # average precision, ties interpolated (see `_interpolated_precision_sum`)
    auprc_b = (
        _interpolated_precision_sum(p, q, cum_tp - p, cum_fp - q).sum(1) / total_pos[:, 0]
    )

    fpr = cum_fp / total_neg
    tpr = cum_tp / total_pos
    fpr_prev = (cum_fp - q) / total_neg
    tpr_prev = (cum_tp - p) / total_pos

    target_fpr = 1.0 - fixed_spec
    in_spec_seg = (fpr_prev <= target_fpr) & (fpr > target_fpr)
    spec_span = np.where(fpr > fpr_prev, fpr - fpr_prev, 1.0)
    sens_at_spec = tpr_prev + (target_fpr - fpr_prev) / spec_span * (tpr - tpr_prev)

    in_sens_seg = (tpr_prev <= fixed_sens) & (tpr > fixed_sens)
    sens_span = np.where(tpr > tpr_prev, tpr - tpr_prev, 1.0)
    fpr_at_sens = fpr_prev + (fixed_sens - tpr_prev) / sens_span * (fpr - fpr_prev)

    # net benefit at the single p_t, at the eligible cutoff that maximises it in this very
    # sample (see `_metrics_from_contingency`) - one point, not a decision curve
    weight = p_t / (1.0 - p_t)
    eligible = cum_tp >= min_pos
    net_benefit = np.where(eligible, (cum_tp - weight * cum_fp) / total, -np.inf).max(1)
    pt_max_b = np.where(eligible, cum_tp / np.maximum(cum_n, 1.0), -np.inf).max(1)

    return {
        "auprc": auprc_b,
        "auprc_lift": np.where(prevalence > 0, auprc_b / prevalence, np.nan),
        "net_benefit_std": np.where(prevalence > 0, net_benefit / prevalence, np.nan),
        "pt_max": pt_max_b,
        "pt_max_lift": np.where(prevalence > 0, pt_max_b / prevalence, np.nan),
        "sens_at_fixed_spec": np.where(in_spec_seg, sens_at_spec, -np.inf).max(1),
        "spec_at_fixed_sens": 1.0 - np.where(in_sens_seg, fpr_at_sens, np.inf).min(1),
        "auroc": auroc_b,
    }


def _bootstrap_cis(
    tbl: pl.DataFrame,
    offsets: set[int],
    fixed_spec: float,
    fixed_sens: float,
    p_t: float,
    min_pos: int,
    cfg: dict,
) -> pl.DataFrame:
    """Percentile CIs for the offsets in `offsets`, one row each."""
    schema = {OFFSET_COL: pl.Int64, **{col: pl.Float64 for col in CI_COLS}}
    # under scope "summary" most strata want no offset at all - skip binning and partitioning
    if not offsets:
        return pl.DataFrame(schema=schema)

    binned = _bin_support(tbl, cfg["max_support"]).partition_by(OFFSET_COL, as_dict=True)
    rng = np.random.default_rng(cfg["seed"])

    rows = []
    for key, group in binned.items():
        offset = key[0]
        if offset not in offsets:
            continue

        counts = np.concatenate([group["p"].to_numpy(), group["q"].to_numpy()]).astype(float) # flatten to the drawable buckets
        total = counts.sum()
        if total <= 0:
            continue
        support = group[_BIN_SCORE].to_numpy() 
        width = len(support)

        draws = rng.multinomial(int(total), counts / total, size=cfg["draws"]).astype(float) # counts / total is the probability vector for the multinomial draw
        sampled = _metrics_from_batch(
            p=draws[:, :width], q=draws[:, width:], fixed_spec=fixed_spec, fixed_sens=fixed_sens, p_t=p_t, min_pos=min_pos
        )

        row = {OFFSET_COL: offset}
        for metric, values in sampled.items():
            finite = values[np.isfinite(values)]
            lo, hi = (np.percentile(finite, [2.5, 97.5]) if finite.size else (np.nan, np.nan))
            row[f"{metric}_lo"], row[f"{metric}_hi"] = float(lo), float(hi)
        rows.append(row)

    return pl.DataFrame(rows, schema=schema)


def _metrics_from_contingency(
    tbl: pl.DataFrame,
    min_samples: int,
    min_pos: int,
    fixed_spec: float,
    fixed_sens: float,
    p_t: float,
) -> pl.DataFrame:
    """One row per offset: counts, AUPRC and its companions, the decision curve, AUROC, operating poitns.

    Every cumulative runs `.over(OFFSET_COL)`, so all offsets are resolved in one pass
    instead of one query per offset.
    """
    schema = {
        OFFSET_COL: pl.Int64, "n": pl.Int64, "n_pos": pl.Int64, "prevalence": pl.Float64,
        "auprc": pl.Float64, "auprc_lift": pl.Float64,
        "net_benefit": pl.Float64, "net_benefit_std": pl.Float64,
        "net_benefit_all": pl.Float64, "nb_threshold": pl.Float64, "pt_max": pl.Float64,
        "pt_max_lift": pl.Float64,
        "spec_at_fixed_sens": pl.Float64, "ppv_at_fixed_sens": pl.Float64,
        "thresh_at_fixed_sens": pl.Float64, "sens_at_fixed_spec": pl.Float64,
        "ppv_at_fixed_spec": pl.Float64, "thresh_at_fixed_spec": pl.Float64,
        "auroc": pl.Float64,
    }
    if tbl.height == 0:
        return pl.DataFrame(schema=schema)

    tbl = tbl.with_columns(
        cum_tp=pl.col("p").cum_sum().over(OFFSET_COL),
        cum_fp=pl.col("q").cum_sum().over(OFFSET_COL),
        cum_n=pl.col("n").cum_sum().over(OFFSET_COL),
        total_pos=pl.col("p").sum().over(OFFSET_COL),
        total_neg=pl.col("q").sum().over(OFFSET_COL),
    )
    # the AUPRC's share of every threshold, ties interpolated; the cumulative counts restart
    # at every offset, so the elementwise helper runs over all offsets at once
    tbl = tbl.with_columns(
        _ap_term=_interpolated_precision_sum(
            tbl["p"].cast(pl.Float64).to_numpy(),
            tbl["q"].cast(pl.Float64).to_numpy(),
            (tbl["cum_tp"] - tbl["p"]).cast(pl.Float64).to_numpy(),
            (tbl["cum_fp"] - tbl["q"]).cast(pl.Float64).to_numpy(),
        )
    ).with_columns(
        # the ROC point this row lands on, and the one before it - the previous cumulative
        # is just `cum - this row`, so no shift is needed
        fpr=pl.col("cum_fp") / pl.col("total_neg"),
        tpr=pl.col("cum_tp") / pl.col("total_pos"),
        fpr_prev=(pl.col("cum_fp") - pl.col("q")) / pl.col("total_neg"),
        tpr_prev=(pl.col("cum_tp") - pl.col("p")) / pl.col("total_pos"),
    )
    # operating points (with linear interpolation) - find segment and interpolate within it
    target_fpr = 1.0 - fixed_spec
    in_spec_seg = (pl.col("fpr_prev") <= target_fpr) & (pl.col("fpr") > target_fpr)
    sens_at_spec = pl.col("tpr_prev") + (
        (target_fpr - pl.col("fpr_prev")) / (pl.col("fpr") - pl.col("fpr_prev"))
    ) * (pl.col("tpr") - pl.col("tpr_prev"))

    in_sens_seg = (pl.col("tpr_prev") <= fixed_sens) & (pl.col("tpr") > fixed_sens)
    fpr_at_sens = pl.col("fpr_prev") + (
        (fixed_sens - pl.col("tpr_prev")) / (pl.col("tpr") - pl.col("tpr_prev"))
    ) * (pl.col("fpr") - pl.col("fpr_prev")) # in simpler terms: y = y0 + (x - x0) * (y1 - y0) / (x1 - x0) and x = fixed_sens


    ppv_at_spec = (sens_at_spec * pl.col("total_pos")) / (
        sens_at_spec * pl.col("total_pos") + target_fpr * pl.col("total_neg")
    )
    ppv_at_sens = (fixed_sens * pl.col("total_pos")) / (
        fixed_sens * pl.col("total_pos") + fpr_at_sens * pl.col("total_neg")
    )

    weight = p_t / (1.0 - p_t) # the exchange rate between the two errors: at 0.002 one true case is worth (1-p)/p = 499 false alarms
    total_n = pl.col("total_pos") + pl.col("total_neg")
    net_benefit = (pl.col("cum_tp") - weight * pl.col("cum_fp")) / total_n # net benefit at every threshold, at the one p_t
    eligible = pl.col("cum_tp") >= min_pos
    # `net_benefit` reports the best eligible cutoff, picked in-sample: it is not a
    # decision curve (one p_t, no range) and is optimistic, since the cutoff is fitted to
    # the very patients it is scored on. A value <= 0 means no cutoff beats treating
    # nobody (net benefit 0). The bootstrap re-picks the cutoff in every draw, so the
    # interval carries that selection; the point estimate does not.

    out = tbl.group_by(OFFSET_COL).agg(
        n=pl.col("n").sum().cast(pl.Int64),
        n_pos=pl.col("p").sum().cast(pl.Int64),
        _auroc_numerator=( # Mann-Whitney U: sum of ranks of the positive class minus the minimum possible sum of ranks
            pl.col("p") * ((pl.col("total_neg") - pl.col("cum_fp")) + 0.5 * pl.col("q")) # p * (tn + 0.5 * q)
        ).sum(),
        _auprc=pl.col("_ap_term").sum() / pl.col("total_pos").first(),  # average precision, ties interpolated
        sens_at_fixed_spec=sens_at_spec.filter(in_spec_seg).max(),
        ppv_at_fixed_spec=ppv_at_spec.filter(in_spec_seg).max(),
        thresh_at_fixed_spec=pl.col(_VALUE).filter(in_spec_seg).max(),
        spec_at_fixed_sens=(1.0 - fpr_at_sens).filter(in_sens_seg).max(), # spec = 1 - fpr
        ppv_at_fixed_sens=ppv_at_sens.filter(in_sens_seg).max(),
        thresh_at_fixed_sens=pl.col(_VALUE).filter(in_sens_seg).max(),
        net_benefit=net_benefit.filter(eligible).max(),
        nb_threshold=pl.col(_VALUE).filter(eligible).sort_by(net_benefit.filter(eligible)).last(),
        pt_max=(pl.col("cum_tp") / pl.col("cum_n")).filter(eligible).max(),
    ).with_columns(n_neg=pl.col("n") - pl.col("n_pos"))

    # only report metrics with enough positives and both classes present. `min_samples`
    # gates on n, which at a prevalence of 0.0013 is never what binds.
    usable = (
        (pl.col("n") >= min_samples)
        & (pl.col("n_pos") >= min_pos)
        & (pl.col("n_neg") > 0)
    )
    gated = ["auprc", "auprc_lift", "net_benefit", "net_benefit_std", "net_benefit_all",
             "nb_threshold", "pt_max", "pt_max_lift", "spec_at_fixed_sens", "ppv_at_fixed_sens",
             "thresh_at_fixed_sens", "sens_at_fixed_spec", "ppv_at_fixed_spec",
             "thresh_at_fixed_spec", "auroc"]

    return (
        out.with_columns(
            prevalence=pl.col("n_pos") / pl.col("n"),
            auroc=pl.col("_auroc_numerator") / (pl.col("n_pos") * pl.col("n_neg")),
            auprc=pl.col("_auprc"),
        )
        .with_columns(
            # the AUPRC no-skill baseline is the stratum's own prevalence, not the run's
            auprc_lift=pl.when(pl.col("prevalence") > 0)
            .then(pl.col("auprc") / pl.col("prevalence"))
            .otherwise(None),
            # standardised against the best any model could do (alert exactly the cases),
            # which is what makes it readable across offsets where the base rate drifts
            net_benefit_std=pl.when(pl.col("prevalence") > 0)
            .then(pl.col("net_benefit") / pl.col("prevalence"))
            .otherwise(None),
            pt_max_lift=pl.when(pl.col("prevalence") > 0)
            .then(pl.col("pt_max") / pl.col("prevalence"))
            .otherwise(None),
            # "alert on everyone" - the other default strategy a score has to beat
            net_benefit_all=pl.col("prevalence") - weight * (1.0 - pl.col("prevalence")),
        )
        .with_columns(pl.when(usable).then(pl.col(col)).otherwise(None) for col in gated)
        .select(list(schema))
    )


def cohorts(windows_df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """The two ways to read a metric-over-time curve.

    reaching_t: all patients present at each offset, so the trend is confounded by the changing
        population.
    reaching_end: only the missions still present at the largest offset, so every T holds the
        same patients and a trend is information alone.
    """
    if windows_df.height == 0:
        return {"reaching_t": windows_df, "reaching_end": windows_df}

    last_offset = windows_df[OFFSET_COL].max()
    survivors = windows_df.filter(pl.col(OFFSET_COL) == last_offset).select(ID_COL)
    return {
        "reaching_t": windows_df,
        "reaching_end": windows_df.join(survivors, on=ID_COL, how="inner"),
    }


def get_metrics(
    windows_df: pl.DataFrame,
    eval_cfg: dict | None = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    cohort_names: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """One row per (cohort, offset, value column).

    Args:
        windows_df: the output of `summarize_windows`.
        eval_cfg: the `evaluation` block - supplies the operating points, `min_positives`
            and the bootstrap settings. Defaults apply when it is absent.
        min_samples: strata smaller than this get null metrics.
        cohort_names: the cohorts of `cohorts` to compute; None computes all of them.

    Returns:
        long-form DataFrame with the columns in `METRIC_COLS`, plus `CI_COLS` when
        `evaluation.bootstrap.enabled` is set.
    """
    value_cols = [c for c in windows_df.columns if c not in (ID_COL, OFFSET_COL, LABEL_COL)]
    if not value_cols:
        raise ValueError("no value columns in the summarized frame")
    all_cohorts = cohorts(windows_df)
    unknown_cohorts = set(cohort_names or ()) - set(all_cohorts)
    if unknown_cohorts:
        raise ValueError(f"unknown cohorts {sorted(unknown_cohorts)} (expected {list(all_cohorts)})")

    fixed_spec, fixed_sens, p_t = operating_points(eval_cfg)
    min_pos = min_positives(eval_cfg)
    boot = bootstrap_settings(eval_cfg)
    missing = missing_score(eval_cfg)
    last_offset = windows_df[OFFSET_COL].max() if windows_df.height else None

    # split cases: all (every case that reaches to the current offset) and those that are long enough for every offset
    frames = []
    for cohort, frame in all_cohorts.items():
        if cohort_names is not None and cohort not in cohort_names:
            continue
        cohort_n = frame.group_by(OFFSET_COL).agg(n_cohort=pl.len())
        for col in value_cols:
            parsed = parse_value_col(col)
            tbl = _contingency(frame, col, missing)
            # windows that carry a score - under "no_alarm" `n` counts every patient, so
            # this is what still says how often the score was there at all
            scored_n = frame.group_by(OFFSET_COL).agg(n_scored=pl.col(col).is_not_null().sum())
            metrics = _metrics_from_contingency(
                tbl, min_samples, min_pos, fixed_spec, fixed_sens, p_t
            )

            if boot["enabled"] and tbl.height:
                if boot["scope"] == "all":
                    wanted = set(metrics[OFFSET_COL].to_list())
                elif cohort == "reaching_end" and parsed["window"] == EXPANDING_LABEL:
                    wanted = {last_offset}
                else:
                    wanted = set()

                wanted &= set(metrics.drop_nulls("auprc")[OFFSET_COL].to_list()) # intersect with the offsets that actually have metrics (don't waste time on empty strata)
                cis = _bootstrap_cis(tbl, wanted, fixed_spec, fixed_sens, p_t, min_pos, boot)
                metrics = metrics.join(cis, on=OFFSET_COL, how="left")

            frames.append(
                cohort_n.join(metrics, on=OFFSET_COL, how="left")
                .join(scored_n, on=OFFSET_COL, how="left")
                .with_columns(pl.col("n").fill_null(0), pl.col("n_pos").fill_null(0))
                .with_columns(coverage=pl.col("n_scored") / pl.col("n_cohort")) # for the comparability between aggregations, not a metric of the score itself
                .with_columns(
                    pl.lit(cohort).alias("cohort"),
                    pl.lit(col).alias("value_col"),
                    **{k: pl.lit(v) for k, v in parsed.items()},
                )
            )

    out = pl.concat(frames, how="diagonal")
    columns = METRIC_COLS + [c for c in CI_COLS if c in out.columns]
    return out.select(columns).sort(["cohort", "value_col", OFFSET_COL])
