"""Cohort, labels and covariates of every dataset ews_eval evaluates.

Each dataset is a package of the same functions, so a new one is a new package plus an
entry in `DATASETS`:

    load_cohort(dataset_cfg)
    load_label(dataset_cfg, label_cfg, patient_ids=None)
    load_covariates(dataset_cfg, covariates_cfg=None, patient_ids=None)

The functions here pick the package by `dataset.name` and check what it returns against
the contract in data/contract.py.
"""
import polars as pl

from ews_eval.data import io, parquet
from ews_eval.data.contract import check_cohort, check_covariates, check_labels

DATASETS = {"parquet": parquet}

# `evaluation.label.ca_mode`, for every label type: everyone, only the patients without a
# cardiac arrest, or only those with one. No dataset here records cardiac arrest with its
# timing, so `no_ca` keeps everyone and `ca` raises.
CA_MODES = ("all", "no_ca", "ca")


def _dataset(dataset_cfg: dict):
    name = dataset_cfg.get("name")
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset name: {name}. Supported names are {', '.join(map(repr, DATASETS))}.")
    return DATASETS[name]


def load_cohort(dataset_cfg: dict) -> pl.DataFrame:
    """The cohort a `dataset` block describes, in the column contract of data/contract.py."""
    return check_cohort(_dataset(dataset_cfg).load_cohort(dataset_cfg))


def load_label(
    dataset_cfg: dict, label_cfg: dict, patient_ids: list | set | None = None
) -> pl.DataFrame:
    """Load the label data for a cohort.

    Args:
        dataset_cfg (dict): the `dataset` block - which source, year and row limit to read.
        label_cfg (dict): the `evaluation.label` block - which endpoint to derive
            (type, window_hours, icd10_code, ca_mode, ...). Kept separate from dataset_cfg
            because the label is a Stage B choice and must not influence the cohort.
            `ca_mode` applies to every label type; without cardiac arrest flags `no_ca`
            keeps everyone and `ca` raises.
        patient_ids (list | set | None): If given, restrict the returned labels to these patient ids.

    Returns:
        pl.DataFrame: one row per patient with the contract columns
            `patient_id, label` - every loader is checked against it here.
    """
    name = dataset_cfg.get("name")
    ca_mode = label_cfg.get("ca_mode", "all")
    if ca_mode not in CA_MODES:
        raise ValueError(f"evaluation.label.ca_mode must be one of {CA_MODES}, got {ca_mode!r}.")
    if ca_mode == "ca":
        raise ValueError(
            f"evaluation.label.ca_mode 'ca' needs cardiac arrest flags, which {name!r} does not "
            f"record."
        )

    df = _dataset(dataset_cfg).load_label(dataset_cfg, label_cfg, patient_ids)
    if ca_mode == "no_ca":
        # no arrest is timed, so there is nobody to drop - the shared eval configs say no_ca
        # for every dataset and keep one endpoint name across them
        io.log(
            f"{name} records no cardiac-arrest timing - ca_mode 'no_ca' has no effect, "
            f"every patient stays",
            df,
        )
    return check_labels(df)


def load_covariates(
    dataset_cfg: dict, covariates_cfg: dict | None = None, patient_ids: list | set | None = None
) -> pl.DataFrame | None:
    """Load the covariates of a cohort, or None if the dataset has none to offer.

    Args:
        dataset_cfg: the `dataset` block - which source, year and row limit to read.
        covariates_cfg: `evaluation.slices.covariates` - only read for a parquet dataset.
        patient_ids: if given, restrict the result to these patient ids.
    """
    df = _dataset(dataset_cfg).load_covariates(dataset_cfg, covariates_cfg, patient_ids)
    return None if df is None else check_covariates(df)
