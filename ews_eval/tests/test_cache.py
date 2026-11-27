"""The cache keys decide whether an old parquet is reused - a wrong key is a silently wrong result."""
import os

import polars as pl
import pytest

from ews_eval.cache import (
    ParquetCache,
    base_payload,
    cohort_payload,
    covariate_payload,
    earlywarn_fingerprint,
    fingerprint,
    label_payload,
    mask_identity,
    scored_payload,
)

DATASET = {"name": "nemsis", "year": 2025, "adult_only": True, "grid_interval_min": 1}
MCAR = {"id": "mcar_10", "type": "mcar", "rate": 0.1, "seed": 42, "enabled": True}
EARLYWARN = {"version": "0.3.1", "commit": "abc"}
MORTALITY = {"type": "mortality", "window_hours": 48}


def test_digests_are_pinned():
    # Every entry in outputs/cache is named by these digests. If one of them moves, the
    # whole cache is silently invalidated (or, worse, a changed payload goes unnoticed) -
    # update the pins only together with a deliberate *_LOGIC_VERSION bump.
    cohort = fingerprint(cohort_payload(DATASET))
    base = fingerprint(base_payload(cohort, MCAR, ["hr", "sbp"]))
    assert fingerprint({"kind": "cohort", "n": 1}) == "c464012dd310"
    assert cohort == "ea5a22994602"
    assert base == "a2498aba921d"
    assert fingerprint(scored_payload(base, "NEWS", "forward", "none", False, EARLYWARN)) == "cb5d6014821b"
    assert fingerprint(label_payload(cohort, DATASET, MORTALITY)) == "978e055014b2"


def test_fingerprint_ignores_key_order_but_not_values():
    assert fingerprint({"a": 1, "b": {"c": 2, "d": 3}}) == fingerprint({"b": {"d": 3, "c": 2}, "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})
    assert fingerprint({"a": [1, 2]}) != fingerprint({"a": [2, 1]}), "list order is content"


def test_cohort_key_follows_the_whole_dataset_block():
    plain = fingerprint(cohort_payload(DATASET))
    assert fingerprint(cohort_payload({**DATASET, "grid_interval_min": 5})) != plain
    assert fingerprint(cohort_payload({**DATASET, "outlier_limits": {"heart_rate": [15, 300]}})) != plain
    assert "file" not in cohort_payload(DATASET), "a dataset we read ourselves has no file identity"


def test_cohort_key_follows_the_file_a_parquet_dataset_points_at(tmp_path):
    # the `dataset` block stays the same while someone edits the file behind it
    path = tmp_path / "cohort.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(path)
    cfg = {"name": "parquet", "path": str(path)}
    before = fingerprint(cohort_payload(cfg))

    pl.DataFrame({"x": [1, 2, 3]}).write_parquet(path)
    assert fingerprint(cohort_payload(cfg)) != before, "an edited cohort file kept its cache key"

    missing = cohort_payload({"name": "parquet", "path": str(tmp_path / "nope.parquet")})
    assert missing["file"]["missing"] is True


def test_mask_identity_keeps_only_what_changes_the_data():
    assert mask_identity({**MCAR, "enabled": False}) == mask_identity(MCAR), "`enabled` is not content"
    assert mask_identity({"id": "full", "enabled": True, "anything": 1}) == {"id": "full"}
    assert mask_identity({**MCAR, "seed": 7}) != mask_identity(MCAR)


def test_base_key():
    # the features matter for every mask but `none`: `full` filters on them, a synthetic
    # mask draws from them (see scoring/masking - the draw depends on the feature list)
    for mask in (MCAR, {"id": "full"}):
        assert fingerprint(base_payload("c", mask, ["hr"])) != fingerprint(base_payload("c", mask, ["hr", "sbp"]))
    none = {"id": "none"}
    assert fingerprint(base_payload("c", none, ["hr"])) == fingerprint(base_payload("c", none, ["hr", "sbp"]))
    assert fingerprint(base_payload("c1", MCAR, ["hr"])) != fingerprint(base_payload("c2", MCAR, ["hr"]))


def test_scored_key():
    def key(imputation, gap, **overrides):
        args = {"base_hash": "b", "ews_model": "NEWS", "imputation_strategy": imputation,
                "gap_strategy": gap, "normalize": False, "earlywarn": EARLYWARN, **overrides}
        return scored_payload(**args)

    # the config spells "no strategy" as "none" - it must be the same arm as a missing one
    assert fingerprint(key("none", "none")) == fingerprint(key(None, None))
    assert fingerprint(key("forward", None)) != fingerprint(key(None, None))
    assert fingerprint(key(None, None, normalize=True)) != fingerprint(key(None, None))
    assert fingerprint(key(None, None, earlywarn={"version": "0.3.2", "commit": "abc"})) != fingerprint(key(None, None))

    # only a gap strategy leaves empty rows unscored (with imputation: the rows before the
    # first measured vital), and only those arms carry the marker - every other scored
    # file keeps its digest
    for imputation, gap in ((None, "assume-normal"), ("forward", "assume-normal")):
        assert key(imputation, gap)["empty_rows"] == "unscored", (imputation, gap)
    for imputation, gap in ((None, None), ("forward", None)):
        assert "empty_rows" not in key(imputation, gap), (imputation, gap)


def test_label_and_covariate_keys():
    labels = fingerprint(label_payload("c", DATASET, MORTALITY))
    assert fingerprint(label_payload("c", DATASET, {**MORTALITY, "window_hours": 24})) != labels
    assert fingerprint(label_payload("c", DATASET, {**MORTALITY, "ca_mode": "no_ca"})) != labels
    assert fingerprint(label_payload("c", {**DATASET, "year": 2024}, MORTALITY)) != labels
    # a shaping knob reaches the labels through the cohort hash, not twice
    assert fingerprint(label_payload("c", {**DATASET, "grid_interval_min": 5}, MORTALITY)) == labels

    covariates = fingerprint(covariate_payload("c", DATASET, None))
    assert fingerprint(covariate_payload("c", DATASET, {"path": "/x.parquet"})) != covariates
    assert fingerprint(covariate_payload("other", DATASET, None)) != covariates


def test_label_key_follows_the_label_file(tmp_path):
    path = tmp_path / "labels.parquet"
    pl.DataFrame({"x": [1]}).write_parquet(path)
    cfg = {"path": str(path)}
    before = fingerprint(label_payload("c", {"name": "parquet"}, cfg))
    pl.DataFrame({"x": [1, 2]}).write_parquet(path)
    assert fingerprint(label_payload("c", {"name": "parquet"}, cfg)) != before


def test_earlywarn_fingerprint_modes():
    assert earlywarn_fingerprint("ignore") == {}
    assert set(earlywarn_fingerprint("version")) == {"version"}
    assert set(earlywarn_fingerprint("commit")) == {"version", "commit"}
    with pytest.raises(ValueError):
        earlywarn_fingerprint("latest")


def test_entry_roundtrip(tmp_path):
    cache = ParquetCache(tmp_path)
    entry = cache.entry("labels", "label_mortality", {"kind": "labels", "n": 1})
    assert entry.path.name == f"label_mortality__{entry.digest}.parquet"
    assert not entry.hit

    calls = []

    def build():
        calls.append(1)
        return pl.DataFrame({"patient_id": [1, 2], "label": [0, 1]})

    df, reused = entry.get_or_compute(build, context={"rows": 2})
    assert not reused and calls == [1]
    df, reused = entry.get_or_compute(build)
    assert reused and calls == [1], "a hit must not rebuild"
    assert df.equals(entry.read())
    assert entry.context() == {"rows": 2}
    assert entry.columns() == ["patient_id", "label"]
    assert entry.scan(["label"]).collect()["label"].to_list() == [0, 1]
    assert not [p for p in os.listdir(entry.path.parent) if p.endswith(".tmp")], "a temp file was left behind"

    assert not ParquetCache(tmp_path, force=True).entry("labels", "label_mortality", entry.payload).hit
