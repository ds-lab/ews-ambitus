import sys

import polars as pl
import pytest
import yaml

from ews_eval.extras.plotting import make_contrast_comparison
from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.contrasts import OUTPUT_SCHEMA
from ews_eval.extras.runs import dataset_label_for
from ews_eval.extras.plotting.make_contrast_comparison import (
    collect,
    dataset_label,
    families_over_offsets,
    forest_figure,
    newest_contrasts,
    over_time_figure,
)

ENDPOINT = "mortality_48h_30min"
FWD_MAX = "NEWS|none|forward|none|score_raw_max_none"
TRIAGE = "NEWS|none|none|none|score_raw_triage_none"
MEWS_TRIAGE = "MEWS|none|none|none|score_raw_triage_none"


def contrast_row(family, ews, offset, arm_a, arm_b, metric="auprc", diff=0.01, reject=True):
    row = {key: None for key in OUTPUT_SCHEMA}
    row.update(
        family=family,
        ews_model=ews,
        level=str(offset),
        **{OFFSET_COL: offset},
        arm_a=arm_a,
        arm_b=arm_b,
        contrast=f"{arm_a} vs {arm_b}",
        metric=metric,
        role="confirmatory" if metric == "auprc" else "secondary",
        n=1000,
        n_pos=50,
        diff=diff,
        diff_lo=diff - 0.004,
        diff_hi=diff + 0.004,
        p=0.001 if metric == "auprc" else None,
        p_holm=0.002 if metric == "auprc" else None,
        reject=reject if metric == "auprc" else None,
    )
    return row


def write_run(root, dataset, timestamp, diff=0.01, ca_mode=None):
    """One Stage B run with contrasts under `root`, as stage_b_evaluate lays it out."""
    run_dir = root / "pred_util" / ENDPOINT / timestamp
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"dataset": {"name": dataset}}))
    if ca_mode is not None:
        (run_dir / "eval_config.yaml").write_text(
            yaml.safe_dump({"evaluation": {"label": {"ca_mode": ca_mode}}})
        )
    rows = [
        contrast_row("over_time", "NEWS", offset, FWD_MAX, TRIAGE, diff=diff * offset / 30)
        for offset in (5, 10, 30)
    ]
    rows += [
        contrast_row("over_time", "MEWS", 30, FWD_MAX, TRIAGE),
        contrast_row("ews_vs_news", "all", 30, MEWS_TRIAGE, TRIAGE, diff=-0.01),
        contrast_row("over_time", "NEWS", 30, FWD_MAX, TRIAGE, metric="auroc"),
    ]
    pl.DataFrame(rows).write_parquet(run_dir / "contrasts.parquet")
    return run_dir


@pytest.fixture
def run_roots(tmp_path):
    mc_med, nemsis = tmp_path / "mcmed_full_run", tmp_path / "nemsis_full_run"
    write_run(mc_med, "mc_med", "20261016_100000")
    newest_mc_med = write_run(mc_med, "mc_med", "20261017_000309")
    # a crashed run leaves its directory without contrasts behind - it must not count
    (mc_med / "pred_util" / ENDPOINT / "20261018_000000").mkdir()
    newest_nemsis = write_run(nemsis, "nemsis", "20261016_202735", diff=0.02)
    return [mc_med, nemsis], [newest_mc_med, newest_nemsis]


def test_newest_contrasts_skips_runs_without_contrasts(run_roots):
    roots, newest = run_roots
    assert newest_contrasts(roots[0], ENDPOINT) == newest[0]


def test_newest_contrasts_refuses_an_endpoint_without_runs(run_roots):
    roots, _newest = run_roots
    with pytest.raises(SystemExit, match="contrasts"):
        newest_contrasts(roots[0], "icu_30min")


@pytest.mark.parametrize(
    "dataset, ca_mode, expected",
    [
        ("nemsis", "no_ca", "NEMSIS (EMS, no CA)"),
        ("nemsis", "ca", "NEMSIS (EMS, CA only)"),
        ("mc_med", "no_ca", "MC-MED (ED)"),  # no arrest timing: no_ca changed nothing
        ("nemsis", "all", "NEMSIS (EMS)"),
    ],
)
def test_dataset_label_names_the_ca_restriction_only_where_it_applied(dataset, ca_mode, expected):
    assert dataset_label_for(dataset, ca_mode) == expected


def test_dataset_label_reads_ca_mode_from_the_run(tmp_path):
    nemsis = write_run(tmp_path / "nemsis_full_run", "nemsis", "20261101_000000", ca_mode="no_ca")
    mc_med = write_run(tmp_path / "mcmed_full_run", "mc_med", "20261101_000000", ca_mode="no_ca")

    assert dataset_label(nemsis) == "NEMSIS (EMS, no CA)"
    assert dataset_label(mc_med) == "MC-MED (ED)"


def test_collect_keeps_one_metric_for_every_ews(run_roots):
    _roots, newest = run_roots
    rows, metric = collect(newest, None)

    assert metric == "auprc"  # the confirmatory metric when none is asked for
    assert set(rows["ews_model"]) == {"NEWS", "MEWS", "all"}
    assert set(rows["metric"]) == {"auprc"}
    assert rows.select("dataset", "dataset_order").unique().sort("dataset_order").rows() == [
        ("MC-MED (ED)", 0),
        ("NEMSIS (EMS)", 1),
    ]
    assert families_over_offsets(rows) == ["over_time"]


def test_collect_cuts_to_one_ews_but_keeps_the_across_ews_families(run_roots):
    _roots, newest = run_roots
    rows, _metric = collect(newest, None, "MEWS")

    assert set(rows["ews_model"]) == {"MEWS", "all"}


def test_collect_refuses_an_unknown_metric_or_ews(run_roots):
    _roots, newest = run_roots
    with pytest.raises(SystemExit, match="metric"):
        collect(newest, "pt_max")
    with pytest.raises(SystemExit, match="EWS"):
        collect(newest, None, "qSOFA")


def test_forest_puts_a_header_per_ews_but_none_across_ews(run_roots):
    _roots, newest = run_roots
    rows, metric = collect(newest, None)

    across_ews = forest_figure(rows.filter(pl.col("family") == "ews_vs_news"), metric, "title")
    tick_labels = [label.get_text() for label in across_ews.axes[0].get_yticklabels()]
    assert tick_labels == ["MEWS triage − NEWS triage"]

    # over_time at T = 30 alone stands in for a per-EWS family at a single offset
    per_ews = rows.filter((pl.col("family") == "over_time") & (pl.col(OFFSET_COL) == 30))
    forest = forest_figure(per_ews, metric, "title")
    tick_labels = [label.get_text() for label in forest.axes[0].get_yticklabels()]
    pair = per_ews["pair"][0]
    assert tick_labels == ["NEWS", pair, "MEWS", pair]


def test_over_time_draws_one_panel_per_ews(run_roots):
    _roots, newest = run_roots
    rows, metric = collect(newest, None)

    figure = over_time_figure(rows.filter(pl.col("family") == "over_time"), metric, "title")
    panel_titles = [axis.get_title(loc="left") for axis in figure.axes if axis.get_visible()]
    assert [title.split(":")[0] for title in panel_titles] == ["NEWS", "MEWS"]


def test_main_writes_one_figure_per_family_csv_and_manifest(run_roots, tmp_path, monkeypatch):
    roots, _newest = run_roots
    out_dir = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_contrast_comparison",
            *map(str, roots),
            "--out-dir",
            str(out_dir),
            "--dpi",
            "50",
        ],
    )
    make_contrast_comparison.main()

    stem = f"contrasts_auprc_{ENDPOINT}"
    assert sorted(path.name for path in out_dir.iterdir()) == [
        f"{stem}.csv",
        f"{stem}_ews_vs_news.png",
        f"{stem}_over_time.png",
        "manifest.json",
    ]
    assert pl.read_csv(out_dir / f"{stem}.csv").height == 10  # 5 rows per dataset


def test_main_with_ews_names_only_the_per_ews_files_after_it(run_roots, tmp_path, monkeypatch):
    roots, _newest = run_roots
    out_dir = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_contrast_comparison",
            *map(str, roots),
            "--ews",
            "MEWS",
            "--out-dir",
            str(out_dir),
            "--dpi",
            "50",
        ],
    )
    make_contrast_comparison.main()

    assert sorted(path.name for path in out_dir.iterdir()) == [
        f"contrasts_auprc_MEWS_{ENDPOINT}.csv",
        f"contrasts_auprc_MEWS_{ENDPOINT}_over_time.png",
        f"contrasts_auprc_{ENDPOINT}_ews_vs_news.png",
        "manifest.json",
    ]
    assert pl.read_csv(out_dir / f"contrasts_auprc_MEWS_{ENDPOINT}.csv").height == 4
