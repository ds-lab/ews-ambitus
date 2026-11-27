"""Covariates someone else prepared, from the file `evaluation.slices.covariates` names."""
import polars as pl

from ews_eval.data import io
from ews_eval.data.contract import CATEGORICAL_COVARIATE_COLS, ID_COL, NUMERIC_COVARIATE_COLS


def load_covariates(
    dataset_cfg: dict, covariates_cfg: dict | None = None, patient_ids: list | set | None = None
) -> pl.DataFrame | None:
    """Covariates someone else prepared, or None when the config names no file.

    The path lives in `evaluation.slices.covariates`, next to the slices it serves, with
    the same `{contract_name: your_column}` renaming as `dataset.columns`.
    """
    path = (covariates_cfg or {}).get("path")
    if not path:
        return None

    df = pl.read_parquet(path)
    renames = {
        their: ours
        for ours, their in ((covariates_cfg or {}).get("columns") or {}).items()
        if their in df.columns
    }
    df = df.rename(renames)
    if ID_COL not in df.columns:
        raise ValueError(
            f"{path} has no {ID_COL!r} column - map it with "
            f"`slices.covariates.columns: {{{ID_COL}: your_id_column}}`."
        )

    # a numeric covariate is cast to a number, a categorical one kept as a string - one
    # blanket Float64 cast would turn a sex column into all-null without saying so
    numeric = [col for col in NUMERIC_COVARIATE_COLS if col in df.columns]
    categorical = [col for col in CATEGORICAL_COVARIATE_COLS if col in df.columns]
    present = [*numeric, *categorical]
    df = df.select(
        ID_COL,
        *[pl.col(col).cast(pl.Float64, strict=False) for col in numeric],
        *[pl.col(col).cast(pl.String, strict=False) for col in categorical],
    )
    if patient_ids is not None:
        df = df.filter(pl.col(ID_COL).is_in(list(patient_ids)))
    io.log(f"read {path} ({', '.join(present) or 'no known covariate'})", df)
    return df
