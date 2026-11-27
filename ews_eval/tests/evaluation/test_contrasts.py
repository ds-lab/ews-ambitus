from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from scipy.stats import bootstrap

from ews_eval.contract import OFFSET_COL
from ews_eval.data.contract import ID_COL, LABEL_COL
from ews_eval.evaluation import contrasts as contrasts_module
from ews_eval.evaluation.contrasts import (
    ArmStore,
    Arm,
    Contrast,
    bucket_counts,
    buckets,
    check_point_estimates,
    contrast_settings,
    expand_contrasts,
    holm,
    joint_table,
    missing_arms,
    paired_bootstrap,
    point_estimates,
    run_contrasts,
)
from ews_eval.evaluation.metrics import CI_METRICS, get_metrics

SPEC, SENS, P_T = 0.95, 0.90, 0.02
EVAL_CFG = {
    "operating_points": {
        "fixed_specificity": SPEC,
        "fixed_sensitivity": SENS,
        "threshold_probability": P_T,
    },
    "min_positives": 20,
    "missing_score": "no_alarm",
}
RUN = {
    "draws": 2000,
    "seed": 1,
    "alpha": 0.05,
    "confirmatory": "auprc",
}
KW = {"fixed_spec": SPEC, "fixed_sens": SENS, "p_t": P_T, "min_pos": 20}
OFFSETS = [0, 5, 10]

# two arms of the same combination's windows, as Stage B would hold them
MAX = Arm("NEWS", "none", None, None, "raw", "max", "none")
LATEST = Arm("NEWS", "none", None, None, "raw", "latest", "none")
CONTRASTS_DIR = Path(__file__).parents[2] / "configs" / "eval" / "contrasts"

# A fixed contrast plan, so the config tests do not follow the shipped contrasts file.
# The tests below index its families by position: 0 varies the gap strategy on both sides,
# 1 varies the imputation of arm_a only, 2 the offset, 3 the ruleset across EWS.
PLAN = """
draws: 10000
seed: 42
alpha: 0.05
confirmatory: auprc
families:
  - name: repeated_measurement_vs_triage
    fixed: {mask_id: none, score_kind: raw, window: none, offset: 30}
    vary: [gap_strategy]
    levels: [none, assume-worst, assume-row-worst]
    arm_a: {aggregation: max, imputation_strategy: forward}
    arm_b: {aggregation: triage, imputation_strategy: none}
  - name: imputation_vs_none
    fixed: {mask_id: none, gap_strategy: none, score_kind: raw, window: none,
            aggregation: max, offset: 30}
    vary: [imputation_strategy]
    levels: [forward, running-mean, linear-extrapolate]
    arm_a: {}
    arm_b: {imputation_strategy: none}
  - name: over_time
    fixed: {mask_id: none, gap_strategy: none, score_kind: raw, window: none}
    vary: [offset]
    levels: [5, 10, 15, 20, 25, 30]
    arm_a: {aggregation: max, imputation_strategy: forward}
    arm_b: {aggregation: triage, imputation_strategy: none}
  - name: ews_vs_news
    fixed: {mask_id: none, imputation_strategy: none, gap_strategy: none,
            score_kind: raw, window: none, aggregation: triage, offset: 30}
    vary: [ews_model]
    levels: [MEWS, CEWS, qSOFA]
    arm_a: {}
    arm_b: {ews_model: NEWS}
"""


def contrast(arm_a: Arm, arm_b: Arm, offset: int = 10, family: str = "f") -> Contrast:
    return Contrast(
        family=family, ews_model=arm_a.ews_model, level="x", offset=offset, arm_a=arm_a, arm_b=arm_b
    )


def correlated(n_patients: int, seed: int, prevalence_shift: float = -3.0, noise: float = 1.5):
    """A label and two integer scores that share the patient's risk but not their noise."""
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n_patients)
    labels = (rng.random(n_patients) < 1 / (1 + np.exp(-(1.2 * risk + prevalence_shift)))).astype(
        np.int64
    )
    scores_a = np.clip(np.round(2 * risk + rng.normal(size=n_patients) * noise + 5), 0, 20)
    scores_b = np.clip(np.round(2 * risk + rng.normal(size=n_patients) * noise + 5), 0, 20)
    return labels, scores_a, scores_b


@pytest.fixture(scope="module")
def windows_df() -> pl.DataFrame:
    n_patients = 20000
    labels, scores_a, scores_b = correlated(n_patients, seed=0)
    patient = np.repeat(np.arange(n_patients), len(OFFSETS))
    offset = np.tile(OFFSETS, n_patients)
    step = offset / 5
    frame = pl.DataFrame(
        {
            ID_COL: patient,
            OFFSET_COL: offset,
            LABEL_COL: labels[patient],
            MAX.value_col: scores_a[patient] + step,
            LATEST.value_col: scores_b[patient] + step,
        }
    ).with_columns(
        # no score for some windows - the no_alarm bucket
        pl.when(pl.col(ID_COL) % 20 == 3)
        .then(None)
        .otherwise(pl.col(LATEST.value_col))
        .alias(LATEST.value_col)
    )
    # every seventh mission ends before the last offset: reaching_end drops it
    return frame.filter(~((pl.col(ID_COL) % 7 == 0) & (pl.col(OFFSET_COL) == OFFSETS[-1])))


@pytest.fixture(scope="module")
def arm_store(windows_df) -> ArmStore:
    arm_store = ArmStore([contrast(MAX, LATEST, offset) for offset in OFFSETS])
    arm_store.add(windows_df, [MAX, LATEST])
    return arm_store


def test_buckets_put_ties_together_and_no_score_last():
    bucket_of_patient, n_buckets = buckets(np.array([3, 7, np.nan, 3, 5], dtype=float))
    assert bucket_of_patient.tolist() == [2, 0, 3, 2, 1]
    assert n_buckets == 4


# Five patients. Buckets in A (7, 5, 3, no score): [2, 0, 3, 2, 1]; in B (2, 1, no score):
# [1, 1, 0, 2, 0]. Cell id = (bucket A * 3 + bucket B) * 2 + label, per patient
# 15, 2, 18, 17, 6 - sorted 2, 6, 15, 17, 18, one patient each.
FIVE_SCORES_A = np.array([3, 7, np.nan, 3, 5], dtype=float)
FIVE_SCORES_B = np.array([1, 1, 2, np.nan, 2], dtype=float)
FIVE_LABELS = np.array([1, 0, 0, 1, 0])


def test_the_joint_table_keeps_one_row_per_cell():
    table = joint_table(FIVE_SCORES_A, FIVE_SCORES_B, FIVE_LABELS)
    assert table.counts.tolist() == [1, 1, 1, 1, 1]
    assert table.label.tolist() == [0, 0, 1, 1, 0]
    assert table.bucket_a.tolist() == [0, 1, 2, 2, 3]
    assert table.bucket_b.tolist() == [1, 0, 1, 2, 0]
    assert (table.n_buckets_a, table.n_buckets_b) == (4, 3)


def test_bucket_counts_sum_each_draws_cells_into_their_buckets():
    table = joint_table(FIVE_SCORES_A, FIVE_SCORES_B, FIVE_LABELS)
    # two draws: the observed table, and one that doubles cells 0 and 4 and drops 1 and 3
    drawn = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 0, 2]], dtype=float)

    positives, negatives = bucket_counts(drawn, table.label, table.bucket_a, table.n_buckets_a)
    assert positives.tolist() == [[0, 0, 2, 0], [0, 0, 1, 0]]
    assert negatives.tolist() == [[1, 1, 0, 1], [2, 0, 0, 2]]

    positives, negatives = bucket_counts(drawn, table.label, table.bucket_b, table.n_buckets_b)
    assert positives.tolist() == [[0, 1, 1], [0, 1, 0]]
    assert negatives.tolist() == [[2, 1, 0], [2, 2, 0]]


def test_each_pairs_table_is_built_once(arm_store, monkeypatch):
    # point_estimates and run_contrasts share the table of every pair - Stage B runs both
    built = []

    def counting_joint_table(*args):
        built.append(args)
        return joint_table(*args)

    monkeypatch.setattr(contrasts_module, "joint_table", counting_joint_table)
    fresh_store = ArmStore([contrast(MAX, LATEST, offset) for offset in OFFSETS])
    fresh_store.keys, fresh_store.values = arm_store.keys, arm_store.values
    contrasts = [contrast(MAX, LATEST, offset) for offset in OFFSETS]
    point_estimates(fresh_store, contrasts, RUN, EVAL_CFG)
    run_contrasts(fresh_store, contrasts, RUN, EVAL_CFG)
    assert len(built) == len(OFFSETS)


def test_point_estimates_are_stage_bs(windows_df, arm_store):
    # validation 1: two independent paths to the same number
    contrasts = [contrast(MAX, LATEST, offset) for offset in OFFSETS]
    got = run_contrasts(arm_store, contrasts, RUN, EVAL_CFG)
    metrics = get_metrics(windows_df, EVAL_CFG).with_columns(
        ews_model=pl.lit("NEWS"),
        mask_id=pl.lit("none"),
        imputation_strategy=pl.lit(None, dtype=pl.String),
        gap_strategy=pl.lit(None, dtype=pl.String),
    )
    # every metric of both arms at every offset
    assert check_point_estimates(contrasts, got, metrics) == len(OFFSETS) * len(CI_METRICS) * 2

    # and only the reaching_end patients are in the pair
    reaching_end = windows_df.filter(pl.col(ID_COL) % 7 != 0)
    assert got["n"].unique().to_list() == [reaching_end[ID_COL].n_unique()]

    # a wrong value is caught
    broken = got.with_columns(value_a=pl.col("value_a") + 1e-6)
    with pytest.raises(RuntimeError, match="in Stage B's metrics"):
        check_point_estimates(contrasts, broken, metrics)


def test_point_estimates_are_run_contrasts_values_without_drawing(arm_store):
    # Stage B checks these before the bootstrap, so a mismatch costs minutes, not hours
    contrasts = [contrast(MAX, LATEST, offset) for offset in OFFSETS]
    estimates = point_estimates(arm_store, contrasts, RUN, EVAL_CFG)
    full = run_contrasts(arm_store, contrasts, RUN, EVAL_CFG)
    keys = ["contrast", OFFSET_COL, "metric"]
    assert estimates.columns == [*keys, "value_a", "value_b"]
    assert estimates.sort(keys).equals(full.select(*keys, "value_a", "value_b").sort(keys))


def test_the_store_keeps_scores_that_float32_would_merge(windows_df):
    # A per-patient offset of 1e-12 keeps every score distinct in float64. float32 cannot
    # resolve it - its spacing near 10 is about 1e-6 - and would turn the scores back into
    # ties, as it did for meanmax and ewm on real data.
    jittered = windows_df.with_columns(
        (pl.col(MAX.value_col) + pl.col(ID_COL) * 1e-12).alias(MAX.value_col),
        (pl.col(LATEST.value_col) + pl.col(ID_COL) * 1e-12).alias(LATEST.value_col),
    )
    arm_store = ArmStore([contrast(MAX, LATEST, offset) for offset in OFFSETS])
    arm_store.add(jittered, [MAX, LATEST])

    # reaching_end leaves out every seventh patient (the fixture ends their mission early)
    stored = jittered.filter(pl.col(ID_COL) % 7 != 0).sort([ID_COL, OFFSET_COL])
    assert np.array_equal(arm_store.values[MAX], stored[MAX.value_col].to_numpy())

    # and the two paths still meet: every metric of both arms at every offset
    contrasts = [contrast(MAX, LATEST, offset) for offset in OFFSETS]
    estimates = point_estimates(arm_store, contrasts, RUN, EVAL_CFG)
    metrics = get_metrics(jittered, EVAL_CFG).with_columns(
        ews_model=pl.lit("NEWS"),
        mask_id=pl.lit("none"),
        imputation_strategy=pl.lit(None, dtype=pl.String),
        gap_strategy=pl.lit(None, dtype=pl.String),
    )
    assert check_point_estimates(contrasts, estimates, metrics) == len(OFFSETS) * len(CI_METRICS) * 2


def test_identical_arms_differ_by_exactly_zero(arm_store):
    # validation 2
    got = run_contrasts(arm_store, [contrast(MAX, MAX)], RUN, EVAL_CFG)
    for row in got.iter_rows(named=True):
        assert row["diff"] == row["diff_lo"] == row["diff_hi"] == row["bias"] == 0.0
        assert row["draws_valid"] == RUN["draws"]
    assert got.filter(pl.col("role") == "confirmatory")["p"].to_list() == [1.0]


def test_joint_table_is_the_patient_bootstrap():
    # validation 3: resampling joint-table cells == scipy's paired bootstrap over patients,
    # in which every drawn patient brings their bucket in A, their bucket in B and their label
    n_patients, draws = 20000, 2000
    labels, scores_a, scores_b = correlated(n_patients, seed=1)
    joint = paired_bootstrap(
        scores_a, scores_b, labels, ["auprc"], draws, np.random.default_rng(2), **KW
    )["auprc"]

    from ews_eval.evaluation.metrics import _metrics_from_batch

    (bucket_a, n_buckets_a), (bucket_b, n_buckets_b) = buckets(scores_a), buckets(scores_b)

    def auprc_diff(drawn_bucket_a, drawn_bucket_b, drawn_labels):
        auprc_per_arm = [
            _metrics_from_batch(
                np.bincount(drawn_bucket, drawn_labels, n_buckets)[None],
                np.bincount(drawn_bucket, 1 - drawn_labels, n_buckets)[None],
                **KW,
            )["auprc"][0]
            for drawn_bucket, n_buckets in (
                (drawn_bucket_a, n_buckets_a),
                (drawn_bucket_b, n_buckets_b),
            )
        ]
        return auprc_per_arm[0] - auprc_per_arm[1]

    # percentile, not scipy's default BCa: the interval paired_bootstrap reports, and BCa's
    # jackknife would cost one more evaluation per patient
    reference = bootstrap(
        (bucket_a, bucket_b, labels),
        auprc_diff,
        paired=True,
        vectorized=False,
        n_resamples=draws,
        method="percentile",
        rng=np.random.default_rng(3),
    )
    # two independent draws of a 2.5% quantile differ by about 0.085 bootstrap sd at
    # 2,000 draws; 0.4 sd is ~4.7 of those, while an unpaired interval misses by ~1.4 sd
    tolerance = 0.4 * reference.standard_error
    assert joint["diff_lo"] == pytest.approx(reference.confidence_interval.low, abs=tolerance)
    assert joint["diff_hi"] == pytest.approx(reference.confidence_interval.high, abs=tolerance)


def test_pairing_narrows_the_interval_of_a_difference():
    # validation 5: the same draws, but each arm's table resampled on its own
    n_patients, draws = 20000, 2000
    labels, scores_a, scores_b = correlated(n_patients, seed=4, noise=0.8)
    paired = paired_bootstrap(
        scores_a, scores_b, labels, ["auprc"], draws, np.random.default_rng(5), **KW
    )["auprc"]

    from ews_eval.evaluation.metrics import _metrics_from_batch

    rng = np.random.default_rng(6)
    drawn = []
    for scores in (scores_a, scores_b):
        bucket_of_patient, n_buckets = buckets(scores)
        table = np.concatenate(
            [
                np.bincount(bucket_of_patient, labels, n_buckets),
                np.bincount(bucket_of_patient, 1 - labels, n_buckets),
            ]
        )
        drawn_counts = rng.multinomial(n_patients, table / n_patients, size=draws).astype(float)
        drawn.append(
            _metrics_from_batch(drawn_counts[:, :n_buckets], drawn_counts[:, n_buckets:], **KW)[
                "auprc"
            ]
        )
    unpaired = np.percentile(drawn[0] - drawn[1], [2.5, 97.5])
    assert paired["diff_hi"] - paired["diff_lo"] < 0.75 * (unpaired[1] - unpaired[0])


def test_calibrated_under_the_null_and_holm_keeps_the_familywise_rate():
    # validation 4: equal true performance, correlated through the shared risk. With 450
    # contrasts the rate has an sd of about 1 point, so the bounds sit ~3-4 sd out; scores_a
    # larger run (900 contrasts, 2,000 draws) gave 4.4%, and an FWER of 3.7%.
    reps, tests_per_family, n_patients, draws = 150, 3, 4000, 1000
    excluded, familywise = 0, 0
    for rep in range(reps):
        rng = np.random.default_rng(100 + rep)
        risk = rng.normal(size=n_patients)
        labels = (rng.random(n_patients) < 1 / (1 + np.exp(-(1.2 * risk - 2.2)))).astype(np.int64)
        p_values = []
        for _ in range(tests_per_family):
            scores_a, scores_b = (
                np.clip(np.round(2 * risk + rng.normal(size=n_patients) * 1.5 + 5), 0, 20)
                for _ in range(2)
            )
            result = paired_bootstrap(scores_a, scores_b, labels, ["auprc"], draws, rng, **KW)[
                "auprc"
            ]
            excluded += not result["diff_lo"] <= 0 <= result["diff_hi"]
            p_values.append(result["p"])
        familywise += bool((holm(p_values) <= 0.05).any())
    assert 0.02 <= excluded / (reps * tests_per_family) <= 0.09
    assert familywise / reps <= 0.09


def test_holm_by_hand():
    # validation 6: sorted 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04,
    # made monotone -> 0.02, 0.03, 0.06, 0.06. Step-down at 0.05: 0.005 <= 0.0125, 0.01 <=
    # 0.0167, 0.03 > 0.025 -> stop; the adjusted values reject the same two.
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert (adjusted <= 0.05).tolist() == [True, False, False, True]


def test_holm_runs_per_family_and_ews_over_the_confirmatory_tests(arm_store):
    got = run_contrasts(
        arm_store,
        [
            contrast(MAX, LATEST, 10, "f"),
            contrast(LATEST, MAX, 10, "f"),
            contrast(MAX, LATEST, 5, "g"),
        ],
        RUN,
        EVAL_CFG,
    )
    tested = got.filter(pl.col("p").is_not_null())
    assert tested["role"].unique().to_list() == ["confirmatory"]
    family_f = tested.filter(pl.col("family") == "f")
    assert family_f["p_holm"].to_list() == pytest.approx(holm(family_f["p"].to_numpy()).tolist())
    family_g = tested.filter(pl.col("family") == "g")
    assert family_g["p_holm"].to_list() == family_g["p"].to_list()  # m = 1
    # the secondary metric: an interval, never a test
    untested = got.filter(pl.col("p").is_null())
    assert untested["role"].unique().to_list() == ["secondary"]
    assert untested["p_holm"].null_count() == untested["reject"].null_count() == untested.height
    assert untested["diff_lo"].null_count() == 0


def test_seeded_per_pair(arm_store):
    # validation 7
    base = [contrast(MAX, LATEST, 10, "f"), contrast(MAX, LATEST, 5, "f")]
    first = run_contrasts(arm_store, base, RUN, EVAL_CFG)
    assert first.equals(run_contrasts(arm_store, base, RUN, EVAL_CFG))

    # a contrast added in front, and the same pair in a second family
    more = [contrast(LATEST, MAX, 0, "f"), *base, contrast(MAX, LATEST, 10, "g")]
    second = run_contrasts(arm_store, more, RUN, EVAL_CFG)
    cols = ["contrast", "metric", OFFSET_COL, "diff", "diff_lo", "diff_hi", "bias"]
    for family in ("f", "g"):
        shared = second.filter((pl.col("family") == family) & (pl.col(OFFSET_COL) == 10)).select(
            cols
        )
        assert shared.equals(first.filter(pl.col(OFFSET_COL) == 10).select(cols))
    assert (
        second.filter((pl.col("family") == "f") & (pl.col(OFFSET_COL) == 5))
        .select(cols)
        .equals(first.filter(pl.col(OFFSET_COL) == 5).select(cols))
    )


def test_p_is_never_zero_when_no_draw_reaches_zero():
    # A clearly better arm A: no draw of A - B falls at or below zero. The p-value counts the
    # observed sample as one more draw (Davison & Hinkley 1997), so it is the smallest value
    # the draws can resolve, 2 / (draws_valid + 1), not 0.
    n_patients, draws = 20000, 99
    labels, scores_a, _ = correlated(n_patients, seed=8, noise=0.3)
    useless_scores = np.random.default_rng(9).integers(0, 20, n_patients).astype(float)
    result = paired_bootstrap(
        scores_a, useless_scores, labels, ["auprc"], draws, np.random.default_rng(10), **KW
    )["auprc"]
    assert result["diff_lo"] > 0
    assert result["draws_valid"] == draws
    assert result["p"] == pytest.approx(2 / (draws + 1))


def test_a_stratum_below_min_positives_is_left_out():
    labels, scores_a, scores_b = correlated(5000, seed=7, prevalence_shift=-7.0)
    assert labels.sum() < KW["min_pos"]
    result = paired_bootstrap(
        scores_a, scores_b, labels, ["auprc"], 100, np.random.default_rng(0), **KW
    )
    assert result["cells"] is None
    assert all(value is None for value in result["auprc"].values())


def test_the_store_refuses_arms_on_other_rows(windows_df):
    arm_store = ArmStore([contrast(MAX, LATEST)])
    arm_store.add(windows_df, [MAX])
    with pytest.raises(SystemExit, match="nothing to pair"):
        arm_store.add(windows_df.filter(pl.col(ID_COL) != 1), [LATEST])


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def plan_cfg() -> dict:
    return {**EVAL_CFG, "contrasts": yaml.safe_load(PLAN)}


@pytest.mark.parametrize("path", sorted(CONTRASTS_DIR.glob("*.yaml")), ids=lambda path: path.name)
def test_a_shipped_contrasts_file_is_valid(path):
    assert contrast_settings({**EVAL_CFG, "contrasts": yaml.safe_load(path.read_text())})


def test_the_planned_families_expand(plan_cfg):
    cfg = contrast_settings(plan_cfg)
    got = expand_contrasts(cfg, ["MEWS", "NEWS"], [0, 5, 10, 15, 20, 25, 30])
    tests = got
    # per EWS 3 + 3 + 6 tests, plus 3 across EWS
    assert len(tests) == 2 * 12 + 3
    assert {contrast.offset for contrast in tests if contrast.family == "over_time"} == {
        5,
        10,
        15,
        20,
        25,
        30,
    }
    assert {contrast.offset for contrast in tests if contrast.family != "over_time"} == {30}
    # levels keep the config's spelling, a gap strategy of None included
    assert [
        contrast.level
        for contrast in tests
        if contrast.family == "repeated_measurement_vs_triage" and contrast.ews_model == "NEWS"
    ] == ["none", "assume-worst", "assume-row-worst"]

    # the varied gap strategy reaches both sides; each side names its own imputation
    worst = next(
        contrast
        for contrast in tests
        if contrast.family == "repeated_measurement_vs_triage"
        and contrast.ews_model == "NEWS"
        and contrast.level == "assume-worst"
    )
    assert worst.arm_a == Arm("NEWS", "none", "forward", "assume-worst", "raw", "max", "none")
    assert worst.arm_b == Arm("NEWS", "none", None, "assume-worst", "raw", "triage", "none")

    # a side that sets the varied key keeps it: the baseline stays unimputed
    imputation = [
        contrast
        for contrast in tests
        if contrast.family == "imputation_vs_none" and contrast.ews_model == "NEWS"
    ]
    assert [contrast.arm_a.imputation_strategy for contrast in imputation] == [
        "forward",
        "running-mean",
        "linear-extrapolate",
    ]
    assert {contrast.arm_b for contrast in imputation} == {
        Arm("NEWS", "none", None, None, "raw", "max", "none")
    }

    # the ruleset family runs once, across EWS, against the NEWS triage
    ews = [contrast for contrast in tests if contrast.family == "ews_vs_news"]
    assert {contrast.ews_model for contrast in ews} == {"all"}
    assert [contrast.arm_a.ews_model for contrast in ews] == ["MEWS", "CEWS", "qSOFA"]
    assert {contrast.arm_b for contrast in ews} == {
        Arm("NEWS", "none", None, None, "raw", "triage", "none")
    }
    assert all(contrast.arm_a.aggregation == "triage" for contrast in ews)

    # forward + max vs triage, no gaps, at T=30 is one pair in two families
    shared = {
        contrast.family
        for contrast in tests
        if contrast.ews_model == "NEWS"
        and contrast.offset == 30
        and contrast.arm_a == Arm("NEWS", "none", "forward", None, "raw", "max", "none")
        and contrast.arm_b == Arm("NEWS", "none", None, None, "raw", "triage", "none")
    }
    assert shared == {"repeated_measurement_vs_triage", "over_time"}


def test_missing_arms_names_what_the_run_lacks(plan_cfg):
    got = expand_contrasts(contrast_settings(plan_cfg), ["NEWS"], [0, 5, 10, 15, 20, 25, 30])
    arms = {contrast.arm_a for contrast in got} | {contrast.arm_b for contrast in got}
    columns: dict[tuple, set[str]] = {}
    for arm in arms:
        columns.setdefault(arm.combination, set()).add(arm.value_col)
    assert missing_arms(got, columns) == []

    del columns[("NEWS", "none", "running-mean", None)]
    assert [arm.label for arm in missing_arms(got, columns)] == [
        "NEWS|none|running-mean|none|score_raw_max_none"
    ]


def edit(cfg: dict, path: list, value) -> dict:
    """A deep copy of the eval config with one key changed (or dropped, for value=...)."""
    import copy

    cfg = copy.deepcopy(cfg)
    node = cfg
    for key in path[:-1]:
        node = node[key]
    if value is ...:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return cfg


@pytest.mark.parametrize(
    "path, value, match",
    [
        (["contrasts", "draws"], 5000, "too few"),
        (["contrasts", "families", 0, "fixed", "offset"], ..., "offset"),
        (["contrasts", "families", 0, "fixed", "offset"], 7.5, "integer"),
        (["contrasts", "offset"], 30, "unknown keys"),
        (["contrasts", "cohort"], "reaching_t", "unknown keys"),
        (["contrasts", "confirmatory"], "brier", "confirmatory"),
        (["contrasts", "secondary"], ["auroc"], "unknown keys"),
        (["contrasts", "typo"], 1, "unknown keys"),
        (["missing_score"], "drop", "no_alarm"),
        (["contrasts", "families", 0, "per"], ["ews_model"], "exactly the keys"),
        (["contrasts", "families", 0, "fixed", "gap_strategy"], "none", "varies"),
        (["contrasts", "families", 0, "fixed", "score_kind"], ..., "leaves"),
        (["contrasts", "families", 0, "arm_a", "offset"], 5, "same offset"),
        (["contrasts", "families", 1, "arm_a", "imputation_strategy"], "forward", "varies nothing"),
        (["contrasts", "families", 0, "arm_b", "ews_model"], "NEWS", "only arm_b names an EWS"),
        (["contrasts", "families", 1, "name"], "repeated_measurement_vs_triage", "duplicate"),
    ],
)
def test_bad_contrast_config_is_refused(plan_cfg, path, value, match):
    with pytest.raises(SystemExit, match=match):
        contrast_settings(edit(plan_cfg, path, value))


def test_masked_arms_and_foreign_offsets_are_refused(plan_cfg):
    masked = contrast_settings(
        edit(plan_cfg, ["contrasts", "families", 0, "fixed", "mask_id"], "full")
    )
    with pytest.raises(SystemExit, match="mask `none` only"):
        expand_contrasts(masked, ["NEWS"], [0, 5, 10, 15, 20, 25, 30])
    with pytest.raises(SystemExit, match="not an offset of the run"):
        expand_contrasts(contrast_settings(plan_cfg), ["NEWS"], [0, 10, 20, 30])


def test_a_triage_arm_with_an_imputation_is_refused(plan_cfg):
    # the triage has no imputation step: naming one is a misread config, not a value to drop
    imputed = contrast_settings(
        edit(plan_cfg, ["contrasts", "families", 0, "arm_b", "imputation_strategy"], "forward")
    )
    with pytest.raises(SystemExit, match="triage arm has no imputation"):
        expand_contrasts(imputed, ["NEWS"], [0, 5, 10, 15, 20, 25, 30])


def test_no_block_no_contrasts():
    assert contrast_settings(EVAL_CFG) is None


def test_a_family_that_loses_tests_to_the_gate_says_so(arm_store, capsys):
    # every test below min_positives: no p-value, no Holm, and a warning naming the family
    gated = {**EVAL_CFG, "min_positives": 10**9}
    got = run_contrasts(
        arm_store,
        [contrast(MAX, LATEST, 10, "f"), contrast(LATEST, MAX, 10, "f")],
        RUN,
        gated,
    )
    assert got["p_holm"].null_count() == got.height
    assert "f / NEWS - 2 of 2 tests have no result" in capsys.readouterr().out
