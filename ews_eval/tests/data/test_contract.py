from datetime import datetime

import polars as pl
import pytest

from ews_eval.data import load_cohort
from ews_eval.data.contract import CLOCK_COL, ID_COL, LABEL_COL, check_cohort, check_covariates, check_labels


def test_check_cohort():
    ok = pl.DataFrame({ID_COL: [1], CLOCK_COL: [datetime(2024, 1, 1)]})
    assert check_cohort(ok) is ok
    with pytest.raises(ValueError, match="missing"):
        check_cohort(ok.drop(CLOCK_COL))
    with pytest.raises(TypeError, match=CLOCK_COL):
        check_cohort(ok.with_columns(pl.col(CLOCK_COL).cast(pl.String)))


def test_check_labels():
    ok = pl.DataFrame({ID_COL: [1, 2], LABEL_COL: [0, 1]})
    assert check_labels(ok) is ok
    with pytest.raises(TypeError, match="not an integer"):
        check_labels(ok.with_columns(pl.col(LABEL_COL).cast(pl.Float64)))
    with pytest.raises(ValueError, match="not unique"):
        check_labels(pl.DataFrame({ID_COL: [1, 1], LABEL_COL: [0, 1]}))


@pytest.mark.parametrize("labels, why", [
    ([0, 2], "a 2 is counted as two positives by every metric"),
    ([0, -1], "a -1 cancels a positive out"),
    ([0, None], "an unlabelled patient has no row, not a null label"),
    ([1, 1], None),
    ([0, 0], None),
])
def test_check_labels_binary(labels, why):
    df = pl.DataFrame({ID_COL: [1, 2], LABEL_COL: labels}, schema={ID_COL: pl.Int64, LABEL_COL: pl.Int8})
    if why is None:
        # one class only is still a valid label frame - the metrics gate it, not the contract
        assert check_labels(df) is df
        return
    with pytest.raises(ValueError, match="not binary"):
        check_labels(df)


def test_check_covariates():
    with pytest.raises(ValueError, match="not unique"):
        check_covariates(pl.DataFrame({ID_COL: [1, 1], "age": [40.0, 41.0]}))


def test_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown dataset name"):
        load_cohort({"name": "eicu"})
