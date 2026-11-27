"""Distinct analysed encounters: the union over endpoints of the labelled encounters whose
trajectory reaches T_max, read from what the newest Stage B run of each endpoint used."""

import json
from datetime import datetime, timedelta

import polars as pl
import pytest

from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL
from ews_eval.extras.distinct_encounters import distinct_encounters

START = datetime(2025, 1, 1)


def write_endpoint_run(root, endpoint, labelled_ids, analysed_count, t_max=30):
    """A Stage B run of one endpoint: encounters 1-5 last 40 min, 6-9 only 10 min."""
    run_dir = root / "pred_util" / endpoint / "20261101_000000"
    run_dir.mkdir(parents=True)
    rows = []
    for patient_id in range(1, 10):
        length = 40 if patient_id <= 5 else 10
        rows += [
            {ID_COL: patient_id, CLOCK_COL: START},
            {ID_COL: patient_id, CLOCK_COL: START + timedelta(minutes=length)},
        ]
    pl.DataFrame(rows).write_parquet(run_dir / "cohort.parquet")
    pl.DataFrame({ID_COL: labelled_ids, LABEL_COL: [0] * len(labelled_ids)}).write_parquet(
        run_dir / "labels.parquet"
    )
    pl.DataFrame({"metric": ["auroc"]}).write_parquet(run_dir / "metrics.parquet")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "offsets": [0, t_max],
                "cohort": {"path": str(run_dir / "cohort.parquet")},
                "labels": {"path": str(run_dir / "labels.parquet")},
                "flow": [{"patients": analysed_count}],
            }
        )
    )


def test_distinct_encounters_are_the_union_of_the_endpoints_reaching_t_max(tmp_path):
    # mortality: 1-3 reach T_max (6 is labelled but too short); icu: 3-5 reach it
    write_endpoint_run(tmp_path, "mortality_48h_30min", [1, 2, 3, 6], analysed_count=3)
    write_endpoint_run(tmp_path, "icu_30min", [3, 4, 5], analysed_count=3)
    per_endpoint, distinct = distinct_encounters(tmp_path, ["mortality_48h_30min", "icu_30min"])
    assert per_endpoint == {"mortality_48h_30min": 3, "icu_30min": 3}
    assert distinct == 5


def test_a_population_that_disagrees_with_the_run_flow_is_an_error(tmp_path):
    write_endpoint_run(tmp_path, "icu_30min", [3, 4, 5], analysed_count=99)
    with pytest.raises(SystemExit, match="flow"):
        distinct_encounters(tmp_path, ["icu_30min"])
