"""The one log line every loader prints."""
import polars as pl

from ews_eval.data.contract import ID_COL


# Every `log` line of the process, for a flow diagram - stage_a_compute writes the cohort's.
steps: list[dict] = []


def log(label: str, df: pl.DataFrame, id_col: str = ID_COL) -> None:
    n_patients = df[id_col].n_unique()
    print(f"  {n_patients:>9,}  Patients, {df.height:>9,}  Rows  │  {label}")
    steps.append({"patients": n_patients, "rows": df.height, "step": label})
