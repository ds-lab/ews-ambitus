"""A foreign dataset: cohort, labels and covariates from parquet files that meet the contract."""
from ews_eval.data.parquet.cohort import load_cohort
from ews_eval.data.parquet.covariates import load_covariates
from ews_eval.data.parquet.labels import load_label
