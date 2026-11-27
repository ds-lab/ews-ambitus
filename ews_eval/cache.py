### Cache of intermediate dataframes to avoid recomputing them on every run. 
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

import polars as pl

from ews_eval.scoring.ews import leaves_empty_rows_unscored

# Bump this whenever code that produces a cache entry changes in a way that would change the output.
# COVARIATE 2: the loaders now carry `sex` beside `age`. An entry cached under version 1
#    holds age alone, and a sex slice reading it would silently skip rather than fail.
# 2: NEMSIS adult_only now converts ePatient_15 through its unit ePatient_16 before
#    comparing to 18 - it used to compare the raw number, so e.g. a 20-*month*-old passed
#    as an "adult". A cohort or a label cached under version 1 is silently wrong for any
#    NEMSIS config with adult_only: true and must be recomputed, not reused.
# LABEL 3, COVARIATE 3: nemsis.age_years nulls a pertinent negative in ePatient_15 itself
#    (7701003 under the years unit was a 7.7M-year-old adult) and any age past 120 years.
#    1,312 of 5.4M NEMSIS 2025 missions. COHORT stays at 2 on purpose: its version is shared
#    by every dataset, and a stale NEMSIS cohort only keeps those missions without a label,
#    so Stage B's inner join drops them anyway. Bump it for the next cohort-changing fix.
# SCORING stays at 1: a gap strategy now leaves grid rows without a measured vital unscored
#    (scoring.ews.score_ews). Only the gap-without-imputation arms change, so they carry an
#    `empty_rows` key in their payload instead - a version bump would re-score every arm.
# COHORT 3: the outlier filter runs on the raw readings inside shape_timeseries instead of
#    on the finished grid. An outlier used to be averaged into its slot first (HR 400 and
#    100 in one slot -> 250, inside the bounds), and a reading that was only an outlier
#    counted towards minimum_timepoints and could set t0 or the mission end.
# MASK 2: a complete case (mask `full`) needs every row that carries a vital of the
#    ruleset to carry all of them. Empty grid slots used to count as incomplete rows, so
#    the arm kept no patient on any 1-minute grid and almost none for NEWS/MEWS at 5.
# COHORT 4: the grid starts at each patient's first reading and a slot is named by its end
#    (timeseries.grid_slot). It used to truncate to the wall clock, so a slot saw up to one
#    interval past its clock - by a different amount per patient - and T=0 held up to a
#    whole interval of readings instead of the first vitals set.
# COHORT 5: shape_timeseries rounds each slot to the ruleset's precision (temp one
#    decimal, every other vital an integer, Int64). A slot mean like HR 90.5 or a converted
#    38.05 °C fell between two closed ranges and scored as missing. AVPU is now
#    Voice / Pain in NEMSIS - earlywarn read the old Verbal / Painful as missing.
# MASK 3: a complete case is judged on the ruleset's parameters the cohort carries; a
#    column the dataset never records no longer empties the arm.
# COHORT 6: only a row carrying a vital some EWS scores (contract.EWS_VITAL_COLS) sets t0,
#    the end or counts as a timepoint - a glucose or etCO2 reading alone used to start the
#    clock. NEMSIS drops the rows taken before this unit's care (eVitals_02). The slot
#    means stay unrounded; earlywarn rounds half-up itself (the grid used
#    half-to-even). Every arm with a gap strategy and an imputation now leaves the rows
#    before the first measured vital unscored too (`empty_rows` in their scored payload).
COHORT_LOGIC_VERSION = 6   # data/<dataset>/cohort.py + data/timeseries.py
MASK_LOGIC_VERSION = 3    # scoring/masking.py + stage_a_compute.apply_full_filter
SCORING_LOGIC_VERSION = 1  # scoring/ews.py (ALIASES, strict, keep_only_scored_columns)
# LABEL 4: NEMSIS mortality - a negative needs a recorded disposition ("not recorded",
#    96% of 2024, used to count as a survivor), an ED death is positive without a
#    timestamp, and the window runs from ED arrival before hospital admission. NEMSIS
#    icd10 - a negative needs a recorded diagnosis that is not one of the codes; a PCR
#    with none (only "not recorded" placeholders, or no row at all) used to be a 0.
#    NEMSIS mortality - CMS 30 "still a patient" is no outcome (was a survivor).
LABEL_LOGIC_VERSION = 4    # data/<dataset>/labels.py
ANALYSIS_LOGIC_VERSION = 1 # missingness_analysis.py (the cohort x labels join)
COVARIATE_LOGIC_VERSION = 3 # data/<dataset>/covariates.py

HASH_LENGTH = 12

EARLYWARN_FINGERPRINT_MODES = ("commit", "version", "ignore")


def fingerprint(payload: dict) -> str:
    """Short, stable digest of a payload dict."""
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def _earlywarn_commit() -> str | None:
    """Commit the installed earlywarn was built from (pyproject pins no rev)."""
    try:
        raw = distribution("earlywarn").read_text("direct_url.json")
    except PackageNotFoundError:
        return None
    if not raw:
        return None
    return json.loads(raw).get("vcs_info", {}).get("commit_id")


def earlywarn_fingerprint(mode: str = "commit") -> dict:
    """Identify the earlywarn build.

    mode="commit"  - version + git commit (two builds of 0.3.1 are distinguishable)
    mode="version" - version only
    mode="ignore"  - nothing; earlywarn updates will not invalidate the cache
    """
    if mode not in EARLYWARN_FINGERPRINT_MODES:
        raise ValueError(
            f"unknown earlywarn fingerprint mode: {mode} "
            f"(expected one of {EARLYWARN_FINGERPRINT_MODES})"
        )
    else:
        if mode == "ignore":
            return {}
        else:
            try:
                ver = version("earlywarn")
            except PackageNotFoundError:
                ver = None

            if mode == "version":
                return {"version": ver}
            elif mode == "commit":
                return {"version": ver, "commit": _earlywarn_commit()}
            else:
                raise ValueError(f"unhandled earlywarn fingerprint mode: {mode}")


def parse_strategy(value: str | None) -> str | None:
    """The config spells "no strategy" as the string "none"; earlywarn wants None."""
    return None if value in (None, "none") else value


def mask_identity(mask_cfg: dict) -> dict:
    """The mask keys that change the resulting data."""
    mask_id = mask_cfg["id"]
    if mask_id in ("full", "none"):
        return {"id": mask_id}
    # `enabled` only decides whether the combination runs at all, not its content
    return {k: v for k, v in mask_cfg.items() if k != "enabled"}


def file_identity(path: str | Path) -> dict:
    """Size and mtime of a file the config only points at.

    For a dataset we read ourselves the `dataset` block *determines* the content.
    For `path: /somewhere/his.parquet` it does not: he edits the file, the block
    stays the same, and he silently gets stale scores. Cheap and slightly fuzzy -
    a rewrite with identical size in the same nanosecond goes unnoticed - but it
    lands in the sidecar, so a surprising hit can always be traced.
    """
    file = Path(path)
    if not file.exists():
        return {"path": str(path), "missing": True}
    st = file.stat()
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def cohort_payload(dataset_cfg: dict) -> dict:
    """The whole `dataset` block, plus the identity of the file it points at."""
    payload = {
        "kind": "cohort",
        "logic_version": COHORT_LOGIC_VERSION,
        "dataset": dataset_cfg,
    }
    if dataset_cfg.get("path"):
        payload["file"] = file_identity(dataset_cfg["path"])
    return payload


def base_payload(cohort_hash: str, mask_cfg: dict, features: list[str]) -> dict:
    """Fingerprint of the (possibly masked/filtered) frame that goes into scoring."""
    payload = {
        "kind": "base",
        "logic_version": MASK_LOGIC_VERSION,
        "cohort": cohort_hash,
        "mask": mask_identity(mask_cfg),
    }
    if mask_cfg["id"] != "none":
        # "full" filters on them, the synthetic masks mask them
        payload["features"] = list(features)
    return payload


def scored_payload(
    base_hash: str,
    ews_model: str,
    imputation_strategy: str | None,
    gap_strategy: str | None,
    normalize: bool,
    earlywarn: dict,
) -> dict:
    return {
        "kind": "scored",
        "logic_version": SCORING_LOGIC_VERSION,
        "base": base_hash,
        "ews_model": ews_model,
        "imputation_strategy": parse_strategy(imputation_strategy),
        "gap_strategy": parse_strategy(gap_strategy),
        "normalize": bool(normalize),
        "earlywarn": earlywarn,
        # only on the arms the rule changes, so every other scored file keeps its digest
        **({"empty_rows": "unscored"} if leaves_empty_rows_unscored(
            parse_strategy(imputation_strategy), parse_strategy(gap_strategy)) else {}),
    }


def label_payload(cohort_hash: str, dataset_cfg: dict, label_cfg: dict) -> dict:
    """Fingerprint of the ground truth Stage B evaluates against."""
    payload = {
        "kind": "labels",
        "logic_version": LABEL_LOGIC_VERSION,
        "cohort": cohort_hash,
        "source": {k: dataset_cfg.get(k) for k in ("name", "year", "limit_patients")},
        "label": label_cfg,
    }
    # the cohort file is already covered by cohort_hash, the label file is not
    if label_cfg.get("path"):
        payload["file"] = file_identity(label_cfg["path"])
    return payload


def covariate_payload(cohort_hash: str, dataset_cfg: dict, covariates_cfg: dict | None) -> dict:
    """Fingerprint of the per-patient metadata the slices are cut from.

    Keyed on the cohort the same way the labels are, because the fetch is restricted to
    its patients. `covariates_cfg` only matters for a parquet dataset, where it names the
    file - that file is not covered by the cohort hash, so its identity is added here.
    """
    payload = {
        "kind": "covariates",
        "logic_version": COVARIATE_LOGIC_VERSION,
        "cohort": cohort_hash,
        "source": {k: dataset_cfg.get(k) for k in ("name", "year", "limit_patients")},
    }
    if covariates_cfg:
        payload["covariates"] = covariates_cfg
        if covariates_cfg.get("path"):
            payload["file"] = file_identity(covariates_cfg["path"])
    return payload


def analysis_payload(cohort_hash: str, labels_hash: str) -> dict:
    """Fingerprint of the cohort joined to its ground truth.

    Both inputs are already fully described by their own digest, so the join is
    determined by the two hashes - no mask, no ruleset, no earlywarn build.
    """
    return {
        "kind": "analysis",
        "logic_version": ANALYSIS_LOGIC_VERSION,
        "cohort": cohort_hash,
        "labels": labels_hash,
    }


class ParquetCache:
    """Looks up parquets by digest and writes them atomically with a sidecar."""

    def __init__(self, root: str | Path, force: bool = False):
        self.root = Path(root)
        self.force = force

    def entry(self, kind: str, name: str, payload: dict) -> "CacheEntry":
        digest = fingerprint(payload)
        path = self.root / kind / f"{name}__{digest}.parquet"
        return CacheEntry(cache=self, digest=digest, path=path, payload=payload)


class CacheEntry:
    def __init__(self, cache: ParquetCache, digest: str, path: Path, payload: dict):
        self.cache = cache
        self.digest = digest
        self.path = path
        self.payload = payload

    @property
    def hit(self) -> bool:
        return self.path.exists() and not self.cache.force

    def read(self, columns: list[str] | None = None) -> pl.DataFrame:
        """Read the entry, optionally projecting to the columns the caller needs."""
        return pl.read_parquet(self.path, columns=columns)

    def scan(self, columns: list[str] | None = None) -> pl.LazyFrame:
        """`read` without materialising it - for entries too large to hold twice."""
        return pl.scan_parquet(self.path).select(columns) if columns else pl.scan_parquet(self.path)

    def columns(self) -> list[str]:
        """The entry's column names, without reading any data."""
        return pl.scan_parquet(self.path).collect_schema().names()

    def context(self) -> dict:
        """The `context` its sidecar recorded at write time - {} if there is none."""
        sidecar = self.path.with_suffix(".json")
        if not sidecar.exists():
            return {}
        return json.loads(sidecar.read_text()).get("context") or {}

    def write(self, df: pl.DataFrame, context: dict | None = None) -> None:
        """Write parquet + sidecar so that a crash never leaves a usable-looking file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sidecar = self.path.with_suffix(".json")
        # per-process temp names: two runs writing the same entry at once (parallel jobs
        # sharing a label or a scored arm) must not interleave into one temp file - each
        # writes its own and the atomic replace lets the last identical copy win
        tmp_parquet = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp_sidecar = sidecar.with_name(f"{sidecar.name}.{os.getpid()}.tmp")

        df.write_parquet(tmp_parquet)
        tmp_sidecar.write_text(
            json.dumps(
                {"hash": self.digest, "payload": self.payload, "context": context or {}},
                indent=2,
                default=str,
            )
        )
        os.replace(tmp_sidecar, sidecar)
        os.replace(tmp_parquet, self.path)

    def get_or_compute(self, build, context: dict | None = None) -> tuple[pl.DataFrame, bool]:
        """Return (df, reused). Only calls `build` on a miss."""
        if self.hit:
            return self.read(), True
        df = build()
        self.write(df, context=context)
        return df, False
