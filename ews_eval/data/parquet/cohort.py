"""A cohort someone else prepared, from a file that meets the contract."""
import polars as pl

from ews_eval.data import io
from ews_eval.data.contract import CLOCK_COL, ID_COL, VITAL_COLS
from ews_eval.data.timeseries import shape_kwargs, shape_timeseries


def load_cohort(dataset_cfg: dict) -> pl.DataFrame:
    """Read a cohort someone else prepared, from a file that meets the contract.

    Everything the file needs to bring is described in data/contract.py; what it
    may leave to us is column *naming* (`dataset.columns`) and dtypes.
    """
    path = dataset_cfg.get("path")
    if not path:
        raise ValueError("dataset.name: 'parquet' needs a `path` to the cohort file.")

    df = pl.read_parquet(path)

    # `dataset.columns` reads {contract_name: their_name}; polars renames the other way
    renames = {
        their: ours
        for ours, their in (dataset_cfg.get("columns") or {}).items()
        if their in df.columns
    }
    df = df.rename(renames)

    missing = [col for col in (ID_COL, CLOCK_COL) if col not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}. Rename the columns in the file or map them "
            f"with `dataset.columns: {{{ID_COL}: your_id_column, ...}}`."
        )

    vitals = [col for col in VITAL_COLS if col in df.columns]
    if not vitals:
        raise ValueError(
            f"{path} carries none of the known vitals {VITAL_COLS} - "
            f"map them with `dataset.columns` or there is nothing to score."
        )

    if df.schema[CLOCK_COL] == pl.String:
        df = df.with_columns(pl.col(CLOCK_COL).str.to_datetime())
    # A parquet carries whatever dtype it was written with, and numbers stored as
    # strings are common enough to be worth the cast. `avpu` is left alone: its values
    # are the categories, not numbers.
    df = df.with_columns(
        pl.col(CLOCK_COL).cast(pl.Datetime),
        *[pl.col(col).cast(pl.Float64, strict=False) for col in vitals if col != "avpu"],
    )

    df = df.select([ID_COL, CLOCK_COL, *vitals])
    io.log(f"read {path} ({', '.join(vitals)})", df)

    return shape_timeseries(df, **shape_kwargs(dataset_cfg))
