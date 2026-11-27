import numpy as np
import polars as pl
import pytest
from scipy.stats import bootstrap
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from ews_eval.contract import OFFSET_COL
from ews_eval.data.contract import ID_COL, LABEL_COL
from ews_eval.evaluation.metrics import _bin_support, _contingency, get_metrics

COL = "score_raw_mean_15m"
OFFSETS = [0, 5, 10, 15]
SPEC, SENS, P_T = 0.95, 0.90, 0.02
CFG = {
    "operating_points": {"fixed_specificity": SPEC, "fixed_sensitivity": SENS,
                         "threshold_probability": P_T},
    "min_positives": 5,
    "bootstrap": {"enabled": True, "draws": 400, "scope": "all", "seed": 7},
}


def davis_goadrich_auprc(labels, scores) -> float:
    """AUPRC as average precision with Davis & Goadrich (2006) interpolation within ties,
    the long way round: walk the tie groups from the highest score down, and give the k-th
    positive of a group with `group_pos` positives and `group_neg` negatives the precision
    at TP = before + k, FP = before + k * group_neg / group_pos. Without ties this is
    sklearn's average precision."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    precisions = []
    tp_before = fp_before = 0
    for score in sorted(set(scores.tolist()), reverse=True):
        in_group = scores == score
        group_pos = int(labels[in_group].sum())
        group_neg = int(in_group.sum()) - group_pos
        for rank in range(1, group_pos + 1):
            true_pos = tp_before + rank
            false_pos = fp_before + rank * group_neg / group_pos
            precisions.append(true_pos / (true_pos + false_pos))
        tp_before += group_pos
        fp_before += group_neg
    return float(np.mean(precisions))


def reaching_t(metrics: pl.DataFrame, offset: int = 0) -> dict:
    return metrics.filter(
        (pl.col(OFFSET_COL) == offset) & (pl.col("cohort") == "reaching_t")
    ).row(0, named=True)


@pytest.fixture(scope="module")
def windows_df() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    # an integer 0..20 score with real signal, so the operating points are not degenerate
    return pl.DataFrame([
        {
            ID_COL: pid,
            OFFSET_COL: off,
            LABEL_COL: label,
            COL: float(np.clip(rng.poisson(3) + 6 * label, 0, 20)),
        }
        for pid in range(20000)
        for label in [int(rng.random() < 0.05)]
        for off in OFFSETS
    ])


def test_against_sklearn(windows_df):
    metrics = get_metrics(windows_df, CFG)
    for off in OFFSETS:
        at_offset = windows_df.filter(pl.col(OFFSET_COL) == off)
        y = at_offset[LABEL_COL].to_numpy()
        x = at_offset[COL].to_numpy()
        got = reaching_t(metrics, off)

        fpr, tpr, _ = roc_curve(y, x)
        prevalence = y.mean()

        # net benefit the long way round: sweep every cutoff, count TP and FP directly
        weight = P_T / (1 - P_T)
        min_pos = CFG["min_positives"]
        alerts = [(x >= c) for c in np.unique(x)]
        want_nb = max(
            (a & (y == 1)).sum() / len(y) - weight * (a & (y == 0)).sum() / len(y)
            for a in alerts if (a & (y == 1)).sum() >= min_pos
        )
        want_pt_max = max(
            (a & (y == 1)).sum() / a.sum()
            for a in alerts if (a & (y == 1)).sum() >= min_pos
        )

        assert got["auroc"] == pytest.approx(roc_auc_score(y, x), abs=1e-9)
        # an integer score, so ties: Davis & Goadrich interpolation, not sklearn's step
        assert got["auprc"] == pytest.approx(davis_goadrich_auprc(y, x), abs=1e-9)
        assert got["auprc_lift"] == pytest.approx(davis_goadrich_auprc(y, x) / prevalence, abs=1e-9)
        assert got["sens_at_fixed_spec"] == pytest.approx(float(np.interp(1 - SPEC, fpr, tpr)), abs=1e-9)
        assert got["spec_at_fixed_sens"] == pytest.approx(1 - float(np.interp(SENS, tpr, fpr)), abs=1e-9)
        assert got["net_benefit"] == pytest.approx(want_nb, abs=1e-12)
        assert got["net_benefit_std"] == pytest.approx(want_nb / prevalence, abs=1e-9)
        assert got["pt_max"] == pytest.approx(want_pt_max, abs=1e-12)
        assert got["pt_max_lift"] == pytest.approx(want_pt_max / prevalence, abs=1e-9)
        assert got["auprc_lo"] <= got["auprc"] <= got["auprc_hi"]


def test_unreachable_fixed_specificity():
    # A stratum whose top bucket is too large for the fixed specificity to be achievable -
    # the same shape as every `assume-worst` configuration in the real run.
    rng = np.random.default_rng(1)
    coarse = pl.DataFrame({
        ID_COL: np.arange(20000),
        OFFSET_COL: np.zeros(20000, dtype=np.int64),
        LABEL_COL: (rng.random(20000) < 0.05).astype(np.int64),
        COL: np.where(rng.random(20000) < 0.2, 1.0, 0.0),
    })
    got = reaching_t(get_metrics(coarse, CFG))
    fpr, tpr, _ = roc_curve(coarse[LABEL_COL].to_numpy(), coarse[COL].to_numpy())
    assert 1 - fpr[fpr > 0].min() < SPEC, "the fixture must make the specificity unreachable"
    assert got["sens_at_fixed_spec"] == pytest.approx(float(np.interp(1 - SPEC, fpr, tpr)), abs=1e-9)


def test_pt_max_is_where_the_decision_curve_crosses_zero():
    # Bisecting the decision curve has to land on the same number, and the model has to
    # be worth using below it and worthless above it.
    rng = np.random.default_rng(2)
    size = 400000
    ident = {**CFG, "min_positives": 20, "bootstrap": {"enabled": False}}
    labels = (rng.random(size) < 0.0013).astype(np.int64)
    labels[:600] = 1
    frame = pl.DataFrame({
        ID_COL: np.arange(size),
        OFFSET_COL: np.zeros(size, dtype=np.int64),
        LABEL_COL: labels,
        # A weak, heavily overlapping signal on purpose. A clean separation leaves the top
        # bucket pure, pt_max a trivial 1.0, and the crossing untested - and it is the
        # overlapping case that matches real data, where negatives outnumber cases 770:1.
        COL: np.clip(rng.poisson(4, size) + 3 * labels, 0, 20).astype(float),
    })
    got = reaching_t(get_metrics(frame, ident))
    tbl = _contingency(frame, COL).with_columns(
        cum_tp=pl.col("p").cum_sum(), cum_fp=pl.col("q").cum_sum())
    keep = tbl["cum_tp"].to_numpy() >= ident["min_positives"]
    tp, fp = tbl["cum_tp"].to_numpy()[keep], tbl["cum_fp"].to_numpy()[keep]
    lo, hi = 0.0, 0.999
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.max(tp - mid / (1 - mid) * fp) > 0:
            lo = mid
        else:
            hi = mid
    assert got["pt_max"] < 1.0, "the overlap must leave the top bucket impure"
    assert got["pt_max"] == pytest.approx(lo, abs=1e-8)


def test_missing_scores_no_alarm_vs_drop(windows_df):
    # A score that is missing for some windows. "no_alarm" keeps every patient and ranks
    # the unscored below every real score - the same as filling them with a value under
    # the minimum; "drop" evaluates the scored ones only.
    holes = windows_df.with_columns(
        pl.when(pl.col(ID_COL) % 7 == 0).then(None).otherwise(pl.col(COL)).alias(COL)
    )
    no_alarm = get_metrics(holes, {**CFG, "bootstrap": {"enabled": False}})
    dropped = get_metrics(holes, {**CFG, "bootstrap": {"enabled": False}, "missing_score": "drop"})
    floor = holes[COL].min() - 1
    for off in OFFSETS:
        at_offset = holes.filter(pl.col(OFFSET_COL) == off)
        got = reaching_t(no_alarm, off)
        y = at_offset[LABEL_COL].to_numpy()
        x = at_offset[COL].fill_null(floor).to_numpy()
        assert got["n"] == got["n_cohort"] == at_offset.height, got
        assert abs(got["coverage"] - at_offset[COL].is_not_null().mean()) < 1e-12, got
        assert abs(got["auroc"] - roc_auc_score(y, x)) < 1e-9, (got["auroc"], roc_auc_score(y, x))
        assert abs(got["auprc"] - davis_goadrich_auprc(y, x)) < 1e-9, (got["auprc"], davis_goadrich_auprc(y, x))

        scored = at_offset.drop_nulls(COL)
        old = reaching_t(dropped, off)
        assert old["n"] == scored.height and old["coverage"] == got["coverage"], old
        assert abs(old["auprc"] - davis_goadrich_auprc(scored[LABEL_COL], scored[COL])) < 1e-9, old


def _frame(scores, labels, offsets=(0,), col=COL) -> pl.DataFrame:
    """One row per (patient, offset); patient i carries scores[i] and labels[i] at every offset."""
    return pl.DataFrame({
        ID_COL: [i for _ in offsets for i in range(len(scores))],
        OFFSET_COL: [o for o in offsets for _ in scores],
        LABEL_COL: [l for _ in offsets for l in labels],
        col: [float(s) if s is not None else None for _ in offsets for s in scores],
    }, schema_overrides={OFFSET_COL: pl.Int64})


def test_by_hand_with_a_tie():
    #   score  5  4  4  2  1  1
    #   label  1  1  0  0  1  0
    # AUROC, positive against negative (a tie counts half):
    #   5 beats all three; 4 beats 2 and 1, ties 4; 1 ties 1      -> (3 + 2.5 + 0.5) / 9
    # AUPRC, one step per distinct score, highest first:
    #   >=5  tp 1 fp 0   precision 1     recall 1/3
    #   >=4  tp 2 fp 1   precision 2/3   recall 2/3
    #   >=2  tp 2 fp 2   precision 1/2   recall 2/3   (no recall gained, adds nothing)
    #   >=1  tp 3 fp 3   precision 1/2   recall 1     -> (1 + 2/3 + 1/2) / 3
    frame = _frame([5, 4, 4, 2, 1, 1], [1, 1, 0, 0, 1, 0])
    got = reaching_t(get_metrics(frame, {**CFG, "min_positives": 1, "bootstrap": {"enabled": False}},
                                 min_samples=1))
    assert (got["n"], got["n_pos"], got["prevalence"]) == (6, 3, 0.5)
    assert got["auroc"] == pytest.approx(6 / 9)
    assert got["auprc"] == pytest.approx((1 + 2 / 3 + 1 / 2) / 3)
    assert got["auprc_lift"] == pytest.approx(got["auprc"] / 0.5)


def test_perfect_and_useless_scores():
    perfect = reaching_t(get_metrics(_frame([9, 8, 7, 1, 1, 0], [1, 1, 1, 0, 0, 0]),
                                     {**CFG, "min_positives": 1, "bootstrap": {"enabled": False}}, min_samples=1))
    assert perfect["auroc"] == 1.0 and perfect["auprc"] == 1.0 and perfect["pt_max"] == 1.0
    assert perfect["sens_at_fixed_spec"] == 1.0 and perfect["spec_at_fixed_sens"] == 1.0
    # one score for everyone ranks no one: AUROC 0.5, AUPRC the prevalence
    flat = reaching_t(get_metrics(_frame([3] * 6, [1, 1, 0, 0, 0, 0]),
                                  {**CFG, "min_positives": 1, "bootstrap": {"enabled": False}}, min_samples=1))
    assert flat["auroc"] == 0.5 and flat["auprc"] == pytest.approx(2 / 6) and flat["auprc_lift"] == pytest.approx(1.0)


def test_by_hand_a_tie_group_is_interpolated():
    # In `test_by_hand_with_a_tie` every tie group holds one positive, so the interpolation
    # and sklearn's step agree. Here a group holds two:
    #   score  5  4  4  4  1
    #   label  1  1  1  0  0
    # >=5: tp 1 fp 0 -> precision 1
    # the group at 4 (2 positives, 1 negative) after tp 1, fp 0; the k-th positive brings
    # k * 1/2 negatives with it:
    #   k = 1: tp 2, fp 0.5 -> 2 / 2.5 = 0.8
    #   k = 2: tp 3, fp 1   -> 3 / 4   = 0.75
    # -> (1 + 0.8 + 0.75) / 3 = 0.85; sklearn's step gives both the group end, 3/4 -> 0.8333
    scores = [5, 4, 4, 4, 1]
    labels = [1, 1, 1, 0, 0]
    got = reaching_t(
        get_metrics(
            _frame(scores, labels),
            {**CFG, "min_positives": 1, "bootstrap": {"enabled": False}},
            min_samples=1,
        )
    )
    assert got["auprc"] == pytest.approx(0.85)
    assert davis_goadrich_auprc(labels, scores) == pytest.approx(0.85)
    assert average_precision_score(labels, scores) == pytest.approx(2.5 / 3)


def test_without_ties_the_auprc_is_sklearns():
    rng = np.random.default_rng(4)
    labels = (rng.random(5000) < 0.05).astype(int)
    scores = rng.normal(size=5000) + labels
    assert len(np.unique(scores)) == len(scores)
    got = reaching_t(
        get_metrics(
            _frame(scores, labels),
            {**CFG, "bootstrap": {"enabled": False}},
        )
    )
    assert got["auprc"] == pytest.approx(average_precision_score(labels, scores), abs=1e-12)


def test_the_batch_engine_interpolates_ties_too():
    # `_metrics_from_batch` serves the bootstrap and the contrasts: each row of the batch is
    # one table of positives and negatives per bucket, highest score first
    from ews_eval.evaluation.metrics import _metrics_from_batch

    rng = np.random.default_rng(9)
    tables = []
    references = []
    for n_windows, prevalence in ((20000, 0.01), (3000, 0.4), (500, 0.1)):
        labels = (rng.random(n_windows) < prevalence).astype(int)
        scores = np.clip(rng.poisson(3, n_windows) + 2 * labels, 0, 15).astype(float)
        # every row of a batch shares one support: buckets 15 (highest) .. 0, some empty
        bucket = (15 - scores).astype(int)
        tables.append(
            (
                np.bincount(bucket, labels, 16),
                np.bincount(bucket, 1 - labels, 16),
            )
        )
        references.append(davis_goadrich_auprc(labels, scores))
    got = _metrics_from_batch(
        np.array([positives for positives, _ in tables]),
        np.array([negatives for _, negatives in tables]),
        fixed_spec=SPEC,
        fixed_sens=SENS,
        p_t=P_T,
        min_pos=1,
    )["auprc"]
    assert got == pytest.approx(references, abs=1e-12)


# When a stratum is too thin to say anything, every metric is null - the counts stay.
#
#   case                  labels                  min_positives  min_samples  metrics
#   enough                3 pos, 3 neg            3              6            yes
#   one positive short    3 pos, 3 neg            4              6            null
#   one sample short      3 pos, 3 neg            3              7            null
#   no negatives          6 pos                   3              6            null (AUROC undefined)
#   no positives          6 neg                   1              6            null, prevalence 0
GATE_SCORES = [6, 5, 4, 3, 2, 1]


@pytest.mark.parametrize("labels, min_pos, min_samples, usable", [
    ([1, 1, 0, 1, 0, 0], 3, 6, True),
    ([1, 1, 0, 1, 0, 0], 4, 6, False),
    ([1, 1, 0, 1, 0, 0], 3, 7, False),
    ([1] * 6, 3, 6, False),
    ([0] * 6, 1, 6, False),
], ids=["enough", "one-positive-short", "one-sample-short", "no-negatives", "no-positives"])
def test_thin_strata_are_gated(labels, min_pos, min_samples, usable):
    got = reaching_t(get_metrics(_frame(GATE_SCORES, labels),
                                 {**CFG, "min_positives": min_pos, "bootstrap": {"enabled": False}},
                                 min_samples=min_samples))
    assert got["n"] == 6 and got["n_pos"] == sum(labels) and got["prevalence"] == sum(labels) / 6
    gated = ["auroc", "auprc", "auprc_lift", "net_benefit", "net_benefit_std", "pt_max",
             "pt_max_lift", "sens_at_fixed_spec", "spec_at_fixed_sens"]
    if usable:
        assert all(got[m] is not None for m in gated), {m: got[m] for m in gated}
    else:
        assert all(got[m] is None for m in gated), {m: got[m] for m in gated if got[m] is not None}


def test_reaching_end_holds_the_same_patients_at_every_offset():
    # 0..3 reach T=10; 4 and 5 stop after T=5. reaching_t counts whoever is there at T,
    # reaching_end only the missions still running at the last offset.
    rows = [(pid, off) for pid in range(6) for off in (0, 5, 10) if not (pid >= 4 and off == 10)]
    frame = pl.DataFrame({
        ID_COL: [p for p, _ in rows], OFFSET_COL: [o for _, o in rows],
        LABEL_COL: [p % 2 for p, _ in rows], COL: [float(p) for p, _ in rows],
    })
    got = get_metrics(frame, {**CFG, "min_positives": 1, "bootstrap": {"enabled": False}}, min_samples=1)
    n = {(r["cohort"], r[OFFSET_COL]): r["n_cohort"] for r in got.rows(named=True)}
    assert n == {("reaching_t", 0): 6, ("reaching_t", 5): 6, ("reaching_t", 10): 4,
                 ("reaching_end", 0): 4, ("reaching_end", 5): 4, ("reaching_end", 10): 4}, n
    # at the last offset the two cohorts are the same patients, so the same numbers
    end = got.filter(pl.col(OFFSET_COL) == 10).drop("cohort")
    assert end[0].equals(end[1])


BOOT_COLS = ["score_raw_mean_none", "score_raw_mean_15m"]


@pytest.fixture(scope="module")
def boot_frame() -> pl.DataFrame:
    rng = np.random.default_rng(3)
    size = 4000
    labels = (rng.random(size) < 0.1).astype(np.int64)
    return pl.DataFrame({
        ID_COL: np.tile(np.arange(size), 3),
        OFFSET_COL: np.repeat([0, 5, 10], size),
        LABEL_COL: np.tile(labels, 3),
        **{c: np.tile(rng.poisson(3, size) + 2 * labels, 3).astype(float) for c in BOOT_COLS},
    })


def _boot(frame, **boot) -> pl.DataFrame:
    return get_metrics(frame, {**CFG, "bootstrap": {"enabled": True, "draws": 200, "seed": 7, **boot}})


def test_bootstrap_summary_scope_brackets_only_the_headline(boot_frame):
    # `summary` puts an interval on one number per column: reaching_end, expanding window,
    # last offset - the one the report tables read
    got = _boot(boot_frame, scope="summary")
    has_ci = got.filter(pl.col("auroc_lo").is_not_null())
    assert has_ci.select("cohort", "window", OFFSET_COL).rows() == [("reaching_end", "none", 10)], has_ci
    row = has_ci.row(0, named=True)
    for metric in ("auroc", "auprc", "pt_max", "sens_at_fixed_spec"):
        assert row[f"{metric}_lo"] <= row[metric] <= row[f"{metric}_hi"], metric


def test_bootstrap_is_seeded_and_never_moves_a_point_estimate(boot_frame):
    first, again = _boot(boot_frame, scope="all"), _boot(boot_frame, scope="all")
    assert first.equals(again), "same seed, different intervals"
    other = _boot(boot_frame, scope="all", seed=8)
    assert not first["auroc_lo"].equals(other["auroc_lo"]), "the seed is ignored"
    # binning the support only cheapens the resampling; the point estimates come from the
    # full table, with or without a bootstrap
    coarse = _boot(boot_frame, scope="all", max_support=2)
    plain = get_metrics(boot_frame, {**CFG, "bootstrap": {"enabled": False}})
    assert coarse.select(plain.columns).equals(plain)
    assert first.select(plain.columns).equals(plain)


def test_cohort_names_computes_only_the_named_cohorts(boot_frame):
    plain_cfg = {**CFG, "bootstrap": {"enabled": False}}
    every = get_metrics(boot_frame, plain_cfg)
    only_end = get_metrics(boot_frame, plain_cfg, cohort_names=("reaching_end",))
    assert only_end.equals(every.filter(pl.col("cohort") == "reaching_end"))
    with pytest.raises(ValueError, match="unknown cohorts"):
        get_metrics(boot_frame, plain_cfg, cohort_names=("reaching_now",))


def test_binning_keeps_the_no_score_windows_in_a_bin_of_their_own():
    # More distinct scores than `max_support`, so the real scores are collapsed into bins.
    # The windows without a score are never alarmed by a real cutoff (`no_alarm`) and must
    # stay last and alone - pooled with the lowest real scores, the resampling would alarm
    # them together with those.
    n_windows, n_distinct, max_support = 1000, 40, 4
    window_ids = np.arange(n_windows)
    scores = (window_ids % n_distinct).astype(float)
    has_no_score = window_ids % 10 == 0
    labels = (window_ids % 3 == 0).astype(np.int64)
    frame = pl.DataFrame(
        {
            OFFSET_COL: np.zeros(n_windows, dtype=np.int64),
            LABEL_COL: labels,
            COL: np.where(has_no_score, np.nan, scores),
        }
    ).with_columns(pl.col(COL).fill_nan(None))

    binned = _bin_support(_contingency(frame, COL), max_support)

    windows_per_bin = (binned["p"] + binned["q"]).to_list()
    assert windows_per_bin[-1] == has_no_score.sum()
    assert binned["p"][-1] == labels[has_no_score].sum()
    assert len(windows_per_bin) - 1 <= max_support  # the real scores still fit the budget
    assert sum(windows_per_bin) == n_windows


def test_bootstrap_is_the_window_bootstrap():
    # resampling the (score, label) cells of the table == scipy's bootstrap over windows, in
    # which every drawn window brings its score and its label
    rng = np.random.default_rng(11)
    n_windows, draws = 20000, 2000
    labels = (rng.random(n_windows) < 0.05).astype(np.int64)
    scores = np.clip(rng.poisson(3, n_windows) + 3 * labels, 0, 20).astype(float)
    frame = pl.DataFrame(
        {
            ID_COL: np.arange(n_windows),
            OFFSET_COL: 0,
            LABEL_COL: labels,
            COL: scores,
        }
    )
    got = reaching_t(
        get_metrics(
            frame,
            {**CFG, "bootstrap": {"enabled": True, "draws": draws, "scope": "all", "seed": 7}},
        )
    )

    from ews_eval.evaluation.metrics import _metrics_from_batch

    # bucket 0 = highest score, the order `_contingency` sorts in: unique on the negated
    # scores, and the inverse is each window's position among them
    distinct_negated, bucket_of_window = np.unique(-scores, return_inverse=True)
    n_buckets = len(distinct_negated)

    def auprc(drawn_buckets, drawn_labels):
        return _metrics_from_batch(
            np.bincount(drawn_buckets, drawn_labels, n_buckets)[None],
            np.bincount(drawn_buckets, 1 - drawn_labels, n_buckets)[None],
            fixed_spec=SPEC,
            fixed_sens=SENS,
            p_t=P_T,
            min_pos=CFG["min_positives"],
        )["auprc"][0]

    # paired: the bucket and the label of one window are drawn together. Percentile, not
    # scipy's default BCa: the interval `_bootstrap_cis` reports
    reference = bootstrap(
        (bucket_of_window, labels),
        auprc,
        paired=True,
        vectorized=False,
        n_resamples=draws,
        method="percentile",
        rng=np.random.default_rng(3),
    )
    # two independent draws of a 2.5% quantile differ by about 0.085 bootstrap sd at
    # 2,000 draws; 0.4 sd is ~4.7 of those
    tolerance = 0.4 * reference.standard_error
    assert got["auprc_lo"] == pytest.approx(reference.confidence_interval.low, abs=tolerance)
    assert got["auprc_hi"] == pytest.approx(reference.confidence_interval.high, abs=tolerance)


@pytest.mark.parametrize("override", [
    {"operating_points": {"fixed_specificity": 1.0}},
    {"operating_points": {"fixed_sensitivity": 0}},
    {"operating_points": {"threshold_probability": True}},
    {"min_positives": 0},
    {"min_positives": True},
    {"missing_score": "zero"},
    {"bootstrap": {"enabled": "yes"}},
    {"bootstrap": {"scope": "some"}},
    {"bootstrap": {"draws": 1}},
    {"bootstrap": {"max_support": 1}},
    {"bootstrap": {"seed": 1.5}},
    {"bootstrap": {"iterations": 100}},
])
def test_bad_config_is_refused(windows_df, override):
    with pytest.raises(SystemExit):
        get_metrics(windows_df.head(10), {**CFG, **override})


def test_no_value_column_is_refused():
    with pytest.raises(ValueError, match="no value columns"):
        get_metrics(pl.DataFrame({ID_COL: [1], OFFSET_COL: [0], LABEL_COL: [1]}))
