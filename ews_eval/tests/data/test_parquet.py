from datetime import datetime

import polars as pl

from ews_eval.data import load_covariates, parquet
from ews_eval.data.contract import AGE_COL, CLOCK_COL, ID_COL, LABEL_COL, SEX_COL


def test_cohort(tmp_path):
    path = str(tmp_path / "cohort.parquet")
    pl.DataFrame({
        # 10:15 and 10:25 are missing, so the grid has something to fill
        "MRN": ["a"] * 5 + ["b"] * 5,
        "TS": [datetime(2024, 1, 1, 10, m) for m in (0, 5, 10, 20, 30)] * 2,
        "BP_SYS": [100.0, 110.0, 120.0, 120.0, 130.0] * 2,
        "PULSE": [80, 80, 85, 90, 90] * 2,
        "AVPU_TXT": ["Alert"] * 10,
    }).write_parquet(path)

    cohort = parquet.load_cohort({
        "path": path,
        "columns": {ID_COL: "MRN", CLOCK_COL: "TS", "sbp": "BP_SYS", "hr": "PULSE", "avpu": "AVPU_TXT"},
        "grid_interval_min": 5,
    })
    assert cohort.height == 14, "two patients on a 5-minute grid from 10:00 to 10:30"
    assert cohort.columns == [ID_COL, CLOCK_COL, "sbp", "hr", "avpu"]


def test_label(tmp_path):
    path = str(tmp_path / "labels.parquet")
    pl.DataFrame({"MRN": ["a", "b", "c"], "died": [1, 0, 1]}).write_parquet(path)

    got = parquet.load_label({}, {"path": path, "columns": {ID_COL: "MRN", LABEL_COL: "died"}})
    assert dict(got.iter_rows()) == {"a": 1, "b": 0, "c": 1}
    assert got.schema[LABEL_COL] == pl.Int8


def test_covariates(tmp_path):
    path = str(tmp_path / "covariates.parquet")
    pl.DataFrame({"MRN": ["a", "b"], "AGE_Y": ["41", "77"], "SEX_F": ["F", "M"]}).write_parquet(path)

    got = load_covariates(
        {"name": "parquet"},
        {"path": path, "columns": {ID_COL: "MRN", AGE_COL: "AGE_Y", SEX_COL: "SEX_F"}},
    )
    assert got[AGE_COL].to_list() == [41.0, 77.0]
    # the age cast must not reach the sex column: a blanket Float64 would null it out
    assert got.schema[SEX_COL] == pl.String, got.schema
    assert got[SEX_COL].to_list() == ["F", "M"], got[SEX_COL].to_list()
    assert load_covariates({"name": "parquet"}, None) is None
