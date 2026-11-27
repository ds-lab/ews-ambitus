"""Paired-bootstrap intervals of the AUROC ranges: the AUROC per draw, the three quantities per
draw, and the bootstrap that ties them together."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ews_eval.extras.make_range_ci import (
    auroc_per_draw,
    bootstrap_ranges,
    range_quantities,
    summarize_draws,
)


@pytest.fixture(scope="module")
def tied_sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    labels = (rng.random(3000) < 0.1).astype(float)
    # an integer score, so ties
    scores = np.clip(rng.poisson(3, 3000) + 2 * labels, 0, 15).astype(float)
    return scores, labels


def test_without_resampling_the_auroc_is_sklearns(tied_sample):
    scores, labels = tied_sample
    got = auroc_per_draw(scores, labels, np.ones((1, len(scores))))
    assert got.shape == (1,)
    assert got[0] == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)


def test_a_weight_counts_a_patient_that_often(tied_sample):
    scores, labels = tied_sample
    rng = np.random.default_rng(1)
    weights = rng.integers(0, 3, size=(2, len(scores))).astype(float)
    got = auroc_per_draw(scores, labels, weights)
    for draw, drawn_counts in enumerate(weights.astype(int)):
        repeated_labels = np.repeat(labels, drawn_counts)
        repeated_scores = np.repeat(scores, drawn_counts)
        assert got[draw] == pytest.approx(
            roc_auc_score(repeated_labels, repeated_scores),
            abs=1e-12,
        )


def test_the_quantities_by_hand():
    # two draws; R_h spans the two mean arms, R_{a,h} every arm
    #   arm            draw 0  draw 1
    #   triage/none    0.70    0.60
    #   mean/none      0.75    0.62
    #   mean/forward   0.72    0.66   <- best in draw 1
    #   max/none       0.80    0.61   <- best in draw 0
    auroc_by_arm = {
        "triage/none": np.array([0.70, 0.60]),
        "mean/none": np.array([0.75, 0.62]),
        "mean/forward": np.array([0.72, 0.66]),
        "max/none": np.array([0.80, 0.61]),
    }
    got = range_quantities(
        auroc_by_arm,
        range_arms=["mean/none", "mean/forward"],
        conventional="triage/none",
    )
    assert got["h_range"] == pytest.approx([0.03, 0.04])
    assert got["ah_range"] == pytest.approx([0.10, 0.06])
    assert got["best_minus_triage"] == pytest.approx([0.10, 0.06])


def test_the_draws_are_paired(tied_sample):
    # two copies of one arm: on the same patients they have the same AUROC in every draw, so
    # their range is 0 in every draw. Drawn independently, it would not be.
    scores, labels = tied_sample
    got = bootstrap_ranges(
        {
            "triage/none": scores,
            "mean/none": scores.copy(),
            "mean/forward": scores.copy(),
        },
        labels,
        range_arms=["mean/none", "mean/forward"],
        conventional="triage/none",
        draws=60,
        seed=3,
    )
    assert got["h_range"] == got["h_range_lo"] == got["h_range_hi"] == 0.0
    assert got["best_minus_triage_lo"] == got["best_minus_triage_hi"] == 0.0
    # equally good arms: the null reference is 0 as well, and 0 does not exceed it
    assert got["h_range_null_q95"] == 0.0
    assert got["h_range_exceeds_null"] is False
    assert got["h_range_fixed_contrast_lo"] == got["h_range_fixed_contrast_hi"] == 0.0


def test_null_reference_and_fixed_contrast_by_hand():
    # full sample (point) and two draws; d = draw - point
    #   arm            point   draw 0  draw 1    d 0     d 1
    #   triage/none    0.70    0.71    0.69     +0.01   -0.01
    #   mean/none      0.75    0.77    0.74     +0.02   -0.01   <- high end of R_h
    #   mean/forward   0.72    0.72    0.73      0      +0.01   <- low end of R_h
    #   max/none       0.80    0.80    0.79      0      -0.01   <- best, high end of R_{a,h}
    # observed: R_h 0.03, R_{a,h} 0.10 (max - triage), best - triage 0.10
    point_auroc = {
        "triage/none": 0.70,
        "mean/none": 0.75,
        "mean/forward": 0.72,
        "max/none": 0.80,
    }
    drawn_auroc = {
        "triage/none": np.array([0.71, 0.69]),
        "mean/none": np.array([0.77, 0.74]),
        "mean/forward": np.array([0.72, 0.73]),
        "max/none": np.array([0.80, 0.79]),
    }
    got = summarize_draws(
        point_auroc,
        drawn_auroc,
        range_arms=["mean/none", "mean/forward"],
        conventional="triage/none",
    )
    assert got["h_range"] == pytest.approx(0.03)
    assert got["ah_range"] == pytest.approx(0.10)
    assert got["best_minus_triage"] == pytest.approx(0.10)

    # null R_h: max - min of d over the two mean arms = 0.02 in both draws
    assert got["h_range_null_q95"] == pytest.approx(0.02)
    # null R_{a,h}: draw 0 0.02 - 0, draw 1 0.01 - (-0.01) = 0.02
    assert got["ah_range_null_q95"] == pytest.approx(0.02)
    # null best - triage: max d - d of triage = 0.02 - 0.01, 0.01 - (-0.01) -> [0.01, 0.02];
    # the 95th percentile interpolates linearly between them
    assert got["best_minus_triage_null_q95"] == pytest.approx(0.01 + 0.95 * 0.01)
    assert got["h_range_exceeds_null"] is True
    assert got["ah_range_exceeds_null"] is True
    assert got["best_minus_triage_exceeds_null"] is True

    # fixed contrast: the arms at the ends of the full sample, differenced in each draw
    assert (got["h_range_arm_high"], got["h_range_arm_low"]) == ("mean/none", "mean/forward")
    assert (got["ah_range_arm_high"], got["ah_range_arm_low"]) == ("max/none", "triage/none")
    assert (got["best_minus_triage_arm_high"], got["best_minus_triage_arm_low"]) == (
        "max/none",
        "triage/none",
    )
    # R_h: mean/none - mean/forward = [0.05, 0.01] -> sorted [0.01, 0.05]
    assert got["h_range_fixed_contrast_lo"] == pytest.approx(0.01 + 0.025 * 0.04)
    assert got["h_range_fixed_contrast_hi"] == pytest.approx(0.01 + 0.975 * 0.04)
    # R_{a,h} and best - triage: max/none - triage/none = [0.09, 0.10]
    for key in ("ah_range", "best_minus_triage"):
        assert got[f"{key}_fixed_contrast_lo"] == pytest.approx(0.09 + 0.025 * 0.01)
        assert got[f"{key}_fixed_contrast_hi"] == pytest.approx(0.09 + 0.975 * 0.01)

    # the descriptive interval: the quantity recomputed in each draw. R_h: |0.77 - 0.72|,
    # |0.74 - 0.73| = [0.05, 0.01] - here the same arms as the fixed contrast
    assert got["h_range_lo"] == pytest.approx(0.01 + 0.025 * 0.04)
    assert got["h_range_hi"] == pytest.approx(0.01 + 0.975 * 0.04)


def test_point_estimate_best_arm_and_seed(tied_sample):
    scores, labels = tied_sample
    rng = np.random.default_rng(2)
    noisy = scores + rng.normal(scale=2.0, size=len(scores))
    scores_by_arm = {
        "triage/none": noisy,
        "mean/none": scores,
        "mean/forward": scores + rng.normal(scale=1.0, size=len(scores)),
    }
    settings = {
        "range_arms": ["mean/none", "mean/forward"],
        "conventional": "triage/none",
        "draws": 120,
    }
    got = bootstrap_ranges(scores_by_arm, labels, seed=5, **settings)
    point_auroc = {name: roc_auc_score(labels, values) for name, values in scores_by_arm.items()}

    assert got["draws"] == 120
    assert got["triage_auroc"] == pytest.approx(point_auroc["triage/none"], abs=1e-12)
    assert got["best_arm"] == max(point_auroc, key=point_auroc.get) == "mean/none"
    assert got["best_auroc"] == pytest.approx(point_auroc["mean/none"], abs=1e-12)
    assert got["h_range"] == pytest.approx(
        abs(point_auroc["mean/none"] - point_auroc["mean/forward"]),
        abs=1e-12,
    )
    assert got["best_minus_triage"] == pytest.approx(
        point_auroc["mean/none"] - point_auroc["triage/none"],
        abs=1e-12,
    )
    for key in ("h_range", "ah_range", "best_minus_triage"):
        assert got[f"{key}_lo"] <= got[f"{key}_hi"]
    # seeded: the same seed gives the same interval, another seed another one
    assert bootstrap_ranges(scores_by_arm, labels, seed=5, **settings) == got
    assert bootstrap_ranges(scores_by_arm, labels, seed=6, **settings) != got
