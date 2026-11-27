import polars as pl
import pytest

from ews_eval.data import load_label
from ews_eval.data.contract import ID_COL, LABEL_COL


@pytest.mark.parametrize(
    "dataset, label",
    [
        ({"name": "parquet"}, {"ca_mode": "ca"}),
        ({"name": "parquet"}, {"ca_mode": "without_ca"}),
    ],
)
def test_ca_mode_rejected(dataset, label):
    # `ca` needs arrest flags, which no dataset here has; an unknown mode is a typo
    with pytest.raises(ValueError):
        load_label(dataset, label)


def test_no_ca_is_a_noop_without_ca_flags(tmp_path, capsys):
    path = str(tmp_path / "labels.parquet")
    pl.DataFrame({"MRN": ["a", "b", "c"], "died": [1, 0, 1]}).write_parquet(path)

    got = load_label(
        {"name": "parquet"},
        {
            "path": path,
            "columns": {ID_COL: "MRN", LABEL_COL: "died"},
            "ca_mode": "no_ca",
        },
    )
    assert dict(got.iter_rows()) == {"a": 1, "b": 0, "c": 1}, "no arrest timing - everyone stays"
    printed = capsys.readouterr().out
    assert "records no cardiac-arrest timing" in printed and "has no effect" in printed, printed
