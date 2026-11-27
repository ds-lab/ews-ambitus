"""The handling heatmap's cells, read straight from a run's summary_contrasts.csv."""

import polars as pl
import pytest

from ews_eval.extras.plotting.make_handling_heatmap import handling_cells


@pytest.fixture
def summary() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "family": ["imputation_vs_none", "imputation_vs_none", "norm_vs_raw", "norm_vs_raw"],
            "ews_model": ["NEWS", "MEWS", "NEWS", "NEWS"],
            "level": ["forward", "forward", "mean", "triage"],
            "auprc_a": [0.30, 0.50, 0.18, 0.10],
            "auprc_b": [0.20, 0.25, 0.20, 0.10],
            "reject": [True, True, False, False],
            "auroc_diff": [0.02, 0.03, -0.01, 0.0],
            "auroc_lo": [0.01, 0.02, -0.02, -0.01],
            "auroc_hi": [0.03, 0.04, 0.005, 0.01],
        }
    )


def test_auprc_cells_are_the_relative_change_and_holm_decides(summary):
    got = handling_cells(summary, "NEWS", "auprc").sort("family")
    assert got["level"].to_list() == ["forward", "mean"]
    assert got["cell_value"].to_list() == pytest.approx([0.5, -0.1])
    assert got["significant"].to_list() == [True, False]


def test_auroc_cells_are_the_difference_and_its_ci_decides(summary):
    got = handling_cells(summary, "NEWS", "auroc").sort("family")
    assert got["cell_value"].to_list() == pytest.approx([0.02, -0.01])
    # the second CI includes 0
    assert got["significant"].to_list() == [True, False]
