from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.stats import mannwhitneyu

from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.contrasts import holm
from ews_eval.evaluation.missingness_shift import (
    missing_shares,
    missingness_shift,
)

START = datetime(2024, 1, 1)


def encounter(patient_id: int, label: int, vitals: dict[str, list[float | None]]) -> list[dict]:
    """One encounter on a 5-minute grid, one slot per list entry; None is a slot without an observation."""
    n_slots = len(next(iter(vitals.values())))
    return [
        {
            ID_COL: float(patient_id),
            CLOCK_COL: START + timedelta(minutes=5 * slot),
            LABEL_COL: label,
            **{vital: values[slot] for vital, values in vitals.items()},
        }
        for slot in range(n_slots)
    ]


def test_missing_shares_are_the_share_of_slots_without_an_observation():
    frame = pl.DataFrame(
        encounter(1, 1, {"hr": [80, None, None, 90], "sbp": [120, 110, 100, 130]})
        + encounter(2, 0, {"hr": [None, None], "sbp": [120, None]})
    )

    shares = missing_shares(frame, ["hr", "sbp"]).sort(ID_COL)

    assert shares[ID_COL].to_list() == [1.0, 2.0]
    assert shares[LABEL_COL].to_list() == [1, 0]
    assert shares["hr"].to_list() == [0.5, 1.0]
    assert shares["sbp"].to_list() == [0.0, 0.5]


def test_shift_points_from_positive_to_negative_encounters():
    # positives miss hr in half their slots, negatives in none; sbp is always measured
    rows = []
    for patient_id in range(20):
        label = int(patient_id < 8)
        hr = [80, None, 80, None] if label else [80, 80, 80, 80]
        rows += encounter(patient_id, label, {"hr": hr, "sbp": [120, 120, 120, 120]})
    frame = pl.DataFrame(rows)

    result = missingness_shift(frame, ["hr"])

    row = result.row(0, named=True)
    assert row["variable"] == "hr"
    assert row["n_pos"] == 8
    assert row["n_neg"] == 12
    assert row["cliffs_delta"] == pytest.approx(1.0)
    # the mean share missing per group, in percent
    assert row["missing_pos_pct"] == pytest.approx(50.0)
    assert row["missing_neg_pct"] == pytest.approx(0.0)
    assert row["p"] < 0.001


def test_shift_matches_mann_whitney_and_is_holm_corrected_over_the_vitals():
    generator = np.random.default_rng(7)
    rows = []
    for patient_id in range(60):
        label = int(patient_id < 25)
        # 6 slots each; positives miss hr a bit more often, rr is noise
        hr = [None if generator.random() < (0.5 if label else 0.3) else 80.0 for _ in range(6)]
        rr = [None if generator.random() < 0.4 else 16.0 for _ in range(6)]
        rows += encounter(patient_id, label, {"hr": hr, "rr": rr})
    frame = pl.DataFrame(rows)

    result = missingness_shift(frame, ["hr", "rr"])

    shares = missing_shares(frame, ["hr", "rr"])
    positive_shares = shares.filter(pl.col(LABEL_COL) == 1)
    negative_shares = shares.filter(pl.col(LABEL_COL) == 0)
    expected_p = [
        mannwhitneyu(positive_shares[vital], negative_shares[vital], alternative="two-sided").pvalue
        for vital in ["hr", "rr"]
    ]
    expected_delta = [
        float(
            np.mean(
                np.sign(
                    np.subtract.outer(
                        positive_shares[vital].to_numpy(), negative_shares[vital].to_numpy()
                    )
                )
            )
        )
        for vital in ["hr", "rr"]
    ]

    assert result["variable"].to_list() == ["hr", "rr"]
    assert result["p"].to_list() == pytest.approx(expected_p)
    assert result["p_holm"].to_list() == pytest.approx(list(holm(np.array(expected_p))))
    assert result["cliffs_delta"].to_list() == pytest.approx(expected_delta)
    assert (result["delta_lo"] <= result["cliffs_delta"]).all()
    assert (result["cliffs_delta"] <= result["delta_hi"]).all()



def test_shift_matches_imperfekts_grouped_comparison_of_the_missing_share():
    # missingness_analysis also runs imperfekt's grouped analysis on the same frame; its
    # `indicated_pct` row is this test with another sign convention and another correction
    from imperfekt import Imperfekt

    generator = np.random.default_rng(11)
    rows = []
    for patient_id in range(40):
        label = int(patient_id < 15)
        hr = [None if generator.random() < (0.6 if label else 0.3) else 80.0 for _ in range(8)]
        rr = [None if generator.random() < 0.4 else 16.0 for _ in range(8)]
        rows += encounter(patient_id, label, {"hr": hr, "rr": rr})
    frame = pl.DataFrame(rows)

    analyzer = Imperfekt(df=frame, id_col=ID_COL, clock_col=CLOCK_COL, cols=["hr", "rr"])
    analyzer.run_grouped_analysis(annotation_col=LABEL_COL, save_results=False)
    imperfekt_rows = analyzer.group_comparison_results.filter(
        (pl.col("aspect") == "intravariable") & (pl.col("metric") == "indicated_pct")
    ).sort("variable")

    result = missingness_shift(frame, ["hr", "rr"]).sort("variable")

    assert result["p"].to_list() == pytest.approx(imperfekt_rows["p_value"].to_list())
    # imperfekt signs delta against its alphabetically first group, label 0 (negatives);
    # the shift signs it positive minus negative
    assert result["cliffs_delta"].to_list() == pytest.approx(
        (-imperfekt_rows["effect_size"]).to_list()
    )
