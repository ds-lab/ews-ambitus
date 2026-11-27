"""The dumbbell's numbers: triage against one trajectory aggregation of one EWS."""

import polars as pl
import pytest

from ews_eval.extras.plotting.make_dumbbell import arm_auroc, endpoint_row, time_label


def arm(ews_model, aggregation, imputation, auroc):
    return {
        "ews_model": ews_model,
        "mask_id": "none",
        "score_kind": "raw",
        "gap_strategy": "none",
        "window": "none",
        "aggregation": aggregation,
        "imputation_strategy": imputation,
        "auroc": auroc,
    }


@pytest.fixture
def arms() -> pl.DataFrame:
    return pl.DataFrame(
        [
            arm("MEWS", "triage", "none", 0.60),
            arm("MEWS", "max", "forward", 0.70),
            arm("MEWS", "max", "none", 0.65),
            arm("NEWS", "triage", "none", 0.80),
        ]
    )


def test_arm_auroc_picks_one_arm_of_one_ews(arms):
    assert arm_auroc(arms, "MEWS", "max", "forward") == 0.70
    assert arm_auroc(arms, "MEWS", "triage", "none") == 0.60


def test_endpoint_row_turns_auprc_into_lift_and_reads_the_auroc_ci(arms):
    contrast = {
        "n": 1000,
        "n_pos": 50,
        "offset_min": 30,
        "auprc_a": 0.20,
        "auprc_b": 0.10,
        "reject": True,
        "auroc_lo": -0.01,
        "auroc_hi": 0.02,
    }
    row = endpoint_row(contrast, arms, "MEWS", "max")
    assert row["triage_lift"] == pytest.approx(2.0)
    assert row["trajectory_lift"] == pytest.approx(4.0)
    assert row["lift_significant"] is True
    assert row["triage_auroc"] == 0.60
    assert row["trajectory_auroc"] == 0.70
    # the CI of the AUROC difference includes 0
    assert row["auroc_significant"] is False


def test_time_label_switches_to_hours_from_one_hour():
    assert time_label(30) == "30 min"
    assert time_label(360) == "6 h"
