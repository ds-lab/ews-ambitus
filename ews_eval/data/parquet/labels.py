"""Labels someone else prepared: one row per patient, `patient_id, label`."""
import polars as pl

from ews_eval.data import io
from ews_eval.data.contract import ID_COL, LABEL_COL


def load_label(
    dataset_cfg: dict, label_cfg: dict, patient_ids: list | set | None = None
) -> pl.DataFrame:
    """Read labels someone else prepared: one row per patient, `patient_id, label`.

    The path lives in the `evaluation.label` block, not in `dataset`, because which
    endpoint to evaluate against is a Stage B choice and must not influence the cohort.
    """
    path = label_cfg.get("path")
    if not path:
        raise ValueError(
            "dataset.name: 'parquet' needs a `path` in the `evaluation.label` block."
        )

    df = pl.read_parquet(path)

    # {contract_name: their_name}, same convention as `dataset.columns`
    renames = {
        their: ours
        for ours, their in (label_cfg.get("columns") or {}).items()
        if their in df.columns
    }
    df = df.rename(renames)

    missing = [col for col in (ID_COL, LABEL_COL) if col not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing {missing}. Rename the columns in the file or map them "
            f"with `label.columns: {{{LABEL_COL}: your_label_column, ...}}`."
        )

    df = df.select(ID_COL, pl.col(LABEL_COL).cast(pl.Int8))
    if patient_ids is not None:
        df = df.filter(pl.col(ID_COL).is_in(list(patient_ids)))

    io.log(f"read {path}", df)
    return df
