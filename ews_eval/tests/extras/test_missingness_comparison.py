"""The missingness comparison across runs: which run and endpoint it reads, the values shift
derived from imperfekt's group comparison, and the measured-slot density."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import yaml

from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.evaluation.contrasts import holm
from ews_eval.extras.missingness_comparison import (
    collect_shift,
    cut_to_t_max,
    density_table,
    endpoint_kind,
    measured_slots,
    missingness_endpoints,
    value_shift,
)

START = datetime(2025, 1, 1)


def write_shift_run(root, endpoint, stamp, cliffs_delta, dataset_name="nemsis"):
    run_dir = root / "missingness" / endpoint / stamp
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"dataset": {"name": dataset_name}}))
    pl.DataFrame(
        {
            "variable": ["hr", "rr"],
            "n_pos": [10, 10],
            "n_neg": [90, 90],
            "missing_pos_pct": [20.0, 40.0],
            "missing_neg_pct": [10.0, 30.0],
            "cliffs_delta": [cliffs_delta, 0.1],
            "delta_lo": [cliffs_delta - 0.1, 0.0],
            "delta_hi": [cliffs_delta + 0.1, 0.2],
            "p": [0.01, 0.2],
            "p_holm": [0.02, 0.2],
        }
    ).write_csv(run_dir / "missingness_shift.csv")
    return run_dir


def test_endpoint_kind_reads_the_kind_off_the_endpoint_name():
    assert endpoint_kind("mortality_48h_30min") == "mortality"
    assert endpoint_kind("mimic_icd10_sepsis") == "sepsis"
    assert endpoint_kind("icu_30min") == "icu"


def test_endpoints_are_found_under_the_run_root_and_can_be_restricted(tmp_path):
    for endpoint in ("mortality_48h_30min", "icu_30min"):
        (tmp_path / "missingness" / endpoint).mkdir(parents=True)
    assert missingness_endpoints(tmp_path, None) == ["icu_30min", "mortality_48h_30min"]
    assert missingness_endpoints(tmp_path, ["icu_30min", "mimic_icu"]) == ["icu_30min"]


def test_two_endpoints_of_one_kind_need_an_explicit_choice(tmp_path):
    for endpoint in ("mortality_48h_30min", "mortality_48h_30min_ca"):
        (tmp_path / "missingness" / endpoint).mkdir(parents=True)
    with pytest.raises(SystemExit, match="--endpoints"):
        missingness_endpoints(tmp_path, None)


def test_collect_shift_takes_the_newest_run_and_labels_dataset_and_kind(tmp_path):
    root = tmp_path / "nemsis_full_run"
    write_shift_run(root, "mortality_48h_30min", "20261101_000000", cliffs_delta=0.5)
    newest = write_shift_run(root, "mortality_48h_30min", "20261102_000000", cliffs_delta=0.3)
    table = collect_shift([root], None)
    assert table["dataset"].unique().to_list() == ["NEMSIS"]
    assert table["kind"].unique().to_list() == ["mortality"]
    assert table["run"].unique().to_list() == [str(newest)]
    # vitals in the fixed order: RR before HR
    assert table["variable"].to_list() == ["rr", "hr"]
    assert table.filter(pl.col("variable") == "hr")["cliffs_delta"].item() == 0.3


def test_value_shift_flips_imperfekts_sign_and_applies_holm_per_endpoint():
    comparisons = pl.DataFrame(
        {
            "aspect": ["preliminary", "preliminary", "preliminary", "other"],
            "metric": ["value_mean", "value_mean", "value_mean", "value_mean"],
            "variable": ["hr", "rr", "unknown_vital", "hr"],
            "effect_size": [0.2, -0.4, 0.9, 0.5],
            "p_value": [0.01, 0.04, 0.001, 0.5],
        }
    )
    descriptives = pl.DataFrame(
        {
            "aspect": ["preliminary"] * 4,
            "metric": ["value_mean"] * 4,
            "variable": ["hr", "hr", "rr", "rr"],
            "group": [0, 1, 0, 1],
            "mean": [80.0, 95.0, 16.0, 20.0],
        }
    )
    got = value_shift(comparisons, descriptives).sort("variable")
    assert got["variable"].to_list() == ["hr", "rr"]
    # imperfekt compares label 0 against label 1; positive minus negative is the negation
    assert got["cliffs_delta"].to_list() == [-0.2, 0.4]
    assert got["p_holm"].to_list() == pytest.approx(holm(np.array([0.01, 0.04])).tolist())
    assert got["mean_pos"].to_list() == [95.0, 20.0]
    assert got["mean_neg"].to_list() == [80.0, 16.0]


def encounter(patient_id, label, minutes_with_values, last_minute, vital="hr"):
    """Rows of one encounter: a vital at `minutes_with_values`, an empty row at `last_minute`."""
    rows = [
        {ID_COL: patient_id, CLOCK_COL: START + timedelta(minutes=minute), vital: 1.0}
        for minute in minutes_with_values
    ]
    rows.append(
        {ID_COL: patient_id, CLOCK_COL: START + timedelta(minutes=last_minute), vital: None}
    )
    return [{**row, LABEL_COL: label} for row in rows]


def test_cut_keeps_encounters_reaching_t_max_and_their_rows_up_to_it():
    frame = pl.DataFrame(
        encounter("reaches", 1, [0, 5, 40], last_minute=50)
        + encounter("too_short", 0, [0, 5], last_minute=20)
    )
    cut = cut_to_t_max(frame, max_offset=30)
    assert cut[ID_COL].unique().to_list() == ["reaches"]
    assert cut[CLOCK_COL].max() == START + timedelta(minutes=5)


def test_measured_slots_count_rows_with_any_ews_vital():
    frame = pl.DataFrame(
        encounter("a", 1, [0, 1, 2], last_minute=30) + encounter("b", 0, [0], last_minute=30)
    )
    got = measured_slots(frame, max_offset=30).sort(ID_COL)
    assert got["slots"].to_list() == [3, 1]
    assert got[LABEL_COL].to_list() == [1, 0]


def test_density_table_bins_slots_and_relates_prevalence_to_the_overall_one():
    encounters = pl.DataFrame(
        {
            ID_COL: list("abcdef"),
            LABEL_COL: [1, 0, 0, 1, 1, 0],
            "slots": [1, 2, 3, 9, 10, 25],
        }
    )
    got = density_table(encounters, dataset="nemsis_full_run", kind="mortality")
    assert got["bin_label"].to_list() == ["1–2", "3–4", "5–9", "≥10"]
    assert got["encounters"].to_list() == [2, 1, 1, 2]
    assert got["positives"].to_list() == [1, 0, 1, 1]
    assert got["share_pct"].sum() == pytest.approx(100)
    assert got["overall_prevalence_pct"].unique().to_list() == [50.0]
    assert got["relative_prevalence"].to_list() == pytest.approx([1.0, 0.0, 2.0, 1.0])
