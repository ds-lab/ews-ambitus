"""The whole pipeline on a foreign parquet dataset - local, no S3, no ClickHouse.

Runs the example configs (configs/example_parquet.yaml + configs/eval/example_parquet_label.yaml)
with only their file paths swapped, so they stay a working entry point for a new dataset.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from ews_eval import (
    make_report,
    missingness_analysis,
    stage_a_compute,
    stage_b_evaluate,
    stage_b_slices,
    stage_b_tech,
)
from ews_eval.contract import OFFSET_COL

CONFIGS = Path(__file__).parents[1] / "configs"
N_PATIENTS = 120


def _write_dataset(root: Path) -> None:
    """Every fourth patient deteriorates; half the patients have gaps in their vitals."""
    rng = np.random.default_rng(0)
    rows, labels, covariates = [], [], []
    for pid in range(N_PATIENTS):
        sick = pid % 4 == 0
        gappy = pid % 2 == 1
        for minute in range(0, 65, 5):
            def vital(healthy: float, ill: float, spread: float) -> float | None:
                if gappy and rng.random() < 0.25:
                    return None
                return float((ill if sick else healthy) + rng.normal(0, spread))
            rows.append({
                "MRN": f"p{pid:03d}",
                "charttime": datetime(2024, 1, 1) + timedelta(minutes=minute),
                "BP_SYS": vital(125, 92, 8), "PULSE": vital(78, 122, 6), "SPO2": vital(97, 90, 1),
                "RESP": vital(15, 26, 2), "TEMP_C": vital(36.9, 38.6, 0.2),
                "AVPU": "Alert", "GCS_TOTAL": 15.0,
            })
        labels.append({"MRN": f"p{pid:03d}", "died_within_48h": int(sick)})
        covariates.append({"MRN": f"p{pid:03d}", "AGE_YEARS": float(20 + pid % 70),
                           "GENDER": "F" if pid % 3 else "M"})
    pl.DataFrame(rows).write_parquet(root / "cohort.parquet")
    pl.DataFrame(labels).write_parquet(root / "labels.parquet")
    pl.DataFrame(covariates).write_parquet(root / "covariates.parquet")


def _write_configs(root: Path) -> tuple[Path, Path]:
    run = yaml.safe_load((CONFIGS / "example_parquet.yaml").read_text())
    run["dataset"]["path"] = str(root / "cohort.parquet")
    # a handful of synthetic positives: the run config lifts the eval config's gate, as a dev config does
    run["min_positives"] = 1
    evaluation = yaml.safe_load((CONFIGS / "eval/example_parquet_label.yaml").read_text())
    evaluation["evaluation"]["label"]["path"] = str(root / "labels.parquet")
    evaluation["evaluation"]["slices"]["covariates"]["path"] = str(root / "covariates.parquet")
    run_path, eval_path = root / "example_parquet.yaml", root / "example_parquet_label.yaml"
    run_path.write_text(yaml.safe_dump(run))
    eval_path.write_text(yaml.safe_dump(evaluation))
    return run_path, eval_path


def _main(module, monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


def _only_run(runs: Path, *parts: str) -> Path:
    found = list(runs.joinpath(*parts).iterdir())
    assert len(found) == 1, found
    return found[0]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> dict:
    """Stage A, Stage B (+ slices, tech, missingness) and every report, once for the module."""
    root = tmp_path_factory.mktemp("pipeline")
    _write_dataset(root)
    run_cfg, eval_cfg = _write_configs(root)
    cache, runs = root / "cache", root / "runs"
    common = ["--cache-dir", str(cache), "--runs-dir", str(runs)]

    with pytest.MonkeyPatch.context() as mp:
        _main(stage_a_compute, mp, "--yaml", str(run_cfg), *common)
        first_pass = {p: p.stat().st_mtime_ns for p in cache.rglob("*.parquet")}
        _main(stage_a_compute, mp, "--yaml", str(run_cfg), *common)
        second_pass = {p: p.stat().st_mtime_ns for p in cache.rglob("*.parquet")}

        _main(stage_b_evaluate, mp, "--yaml", str(run_cfg), "--eval", str(eval_cfg), *common)
        _main(stage_b_slices, mp, "--yaml", str(run_cfg), "--eval", str(eval_cfg), *common)
        _main(stage_b_tech, mp, "--yaml", str(run_cfg), *common)
        _main(missingness_analysis, mp, "--yaml", str(run_cfg), "--eval", str(eval_cfg), *common)

        config = run_cfg.stem
        found = {
            "pred_util": _only_run(runs, config, "pred_util", eval_cfg.stem),
            "slices": _only_run(runs, config, "slices", eval_cfg.stem),
            "tech": _only_run(runs, config, "tech"),
            "missingness": _only_run(runs, config, "missingness", eval_cfg.stem),
        }
        for kind in ("pred_util", "slices", "tech"):
            _main(make_report, mp, "--run", str(found[kind]), "--out-dir", str(root / "reports" / kind))

    return {**found, "root": root, "first_pass": first_pass, "second_pass": second_pass}


def test_stage_a_reuses_its_cache(pipeline):
    assert pipeline["first_pass"], "Stage A wrote nothing"
    assert pipeline["second_pass"] == pipeline["first_pass"], "a second Stage A run recomputed an entry"


def _manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def test_stage_a_records_the_cohort_flow(pipeline):
    # the Stage A run that built the cohort records the loader's steps, ending in the cohort;
    # the second run reuses the cached cohort and records none
    compute_runs = sorted((pipeline["root"] / "runs" / "example_parquet" / "compute").iterdir())
    flows = [_manifest(run_dir)["cohort_flow"] for run_dir in compute_runs]
    assert len(flows) == 2 and flows[1] is None, flows
    assert flows[0], "the Stage A run that built the cohort recorded no cohort_flow"
    assert list(flows[0][0]) == ["patients", "rows", "step"], flows[0]
    assert flows[0][-1]["step"] == "final cohort, upsampled to the grid", flows[0]


def test_stage_b_records_the_label_flow(pipeline):
    # stage_b_evaluate runs before slices and missingness, so it is the run that fetches the
    # labels; the parquet loader logs one step and `ca_mode` defaults to `all` (no CA step)
    flow = _manifest(pipeline["pred_util"])["label_flow"]
    assert flow == [
        {
            "patients": 120,
            "rows": 120,
            "step": f"read {pipeline['root'] / 'labels.parquet'}",
        },
    ], flow
    assert list(flow[0]) == ["patients", "rows", "step"], flow


def test_stage_b_records_the_evaluation_flow(pipeline):
    # 120 patients at minutes 0..60, all kept by the grid filter and all labelled; every
    # fourth deteriorates (30); offsets end at 60 and every trajectory spans 60 minutes
    flow = _manifest(pipeline["pred_util"])["flow"]
    assert flow == [
        {
            "step": "cohort",
            "patients": 120,
            "positives": None,
        },
        {
            "step": "labelled",
            "patients": 120,
            "positives": 30,
        },
        {
            "step": "reaching_end (T_max = 60)",
            "patients": 120,
            "positives": 30,
        },
    ], flow
    patients = [row["patients"] for row in flow]
    assert all(later <= earlier for earlier, later in zip(patients, patients[1:])), flow


def test_evaluation_flow_matches_the_metrics(pipeline):
    flow = _manifest(pipeline["pred_util"])["flow"]
    reaching_end = next(row for row in flow if row["step"] == "reaching_end (T_max = 60)")
    metrics = pl.read_parquet(pipeline["pred_util"] / "metrics.parquet")
    at_end = (
        metrics.filter(
            (pl.col("mask_id") == "none")
            & (pl.col("cohort") == "reaching_end")
            & (pl.col(OFFSET_COL) == 60)
        )
        .select("n_cohort", "n_pos")
        .unique()
    )
    assert at_end.rows() == [(reaching_end["patients"], reaching_end["positives"])], at_end


def test_stage_b_metrics(pipeline):
    metrics = pl.read_parquet(pipeline["pred_util"] / "metrics.parquet")
    assert set(metrics["mask_id"]) == {"full", "none", "mcar_10"}
    assert set(metrics[OFFSET_COL]) == set(range(0, 65, 5))
    # the deterioration is unmistakable, so the unrepaired score has to find it
    plain = metrics.filter(
        (pl.col("mask_id") == "none") & (pl.col("imputation_strategy").fill_null("none") == "none")
        & (pl.col("gap_strategy").fill_null("none") == "none") & (pl.col("aggregation") == "max")
        & (pl.col(OFFSET_COL) == 60) & (pl.col("cohort") == "reaching_t")
    )
    assert plain.height and plain["auroc"].min() > 0.9, plain.select("window", "auroc", "n")


def test_stage_b_latest_minus_triage(pipeline):
    metrics = pl.read_parquet(pipeline["pred_util"] / "metrics.parquet")
    change = metrics.filter(pl.col("aggregation") == "latest-triage")
    # every arm carries it, under each of its gap strategies; the triage baseline does not
    assert set(change["gap_strategy"].fill_null("none")) == {"none", "assume-normal"}
    assert "triage" not in set(change["scored_hash"])
    # at T=0 the latest score and the triage score read the same first slot of the unmasked
    # cohort, so the difference is 0 for everyone and ranks no one above anyone else
    at_start = change.filter(
        (pl.col("mask_id") == "none") & (pl.col(OFFSET_COL) == 0) & (pl.col("cohort") == "reaching_t")
    )
    assert at_start.height and set(at_start["auroc"]) == {0.5}, at_start.select(
        "imputation_strategy", "gap_strategy", "window", "auroc"
    )


def test_slices(pipeline):
    slices = pl.read_parquet(pipeline["slices"] / "slice_metrics.parquet")
    assert {"age", "sex"} <= set(slices["slice_var"]), set(slices["slice_var"])
    # the triage baseline is sliced like an arm: the whole population and every level
    triage = slices.filter(pl.col("scored_hash") == "triage")
    assert set(triage["aggregation"]) == {"triage"}
    assert set(triage["slice_var"]) == set(slices["slice_var"]), set(triage["slice_var"])


def test_tech(pipeline):
    tech = pl.read_parquet(pipeline["tech"] / "tech_metrics.parquet")
    assert set(tech["mask_id"]) == {"mcar_10"}, "only a synthetic mask has a reconstruction error"
    assert tech.height


def test_missingness(pipeline):
    assert (pipeline["missingness"] / "completeness").is_dir()


@pytest.mark.parametrize("kind", ["pred_util", "slices", "tech"])
def test_reports_render(pipeline, kind):
    report = pipeline["root"] / "reports" / kind / "report.html"
    assert report.exists() and report.stat().st_size > 10_000
