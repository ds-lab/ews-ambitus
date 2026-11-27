"""The over-time plot of one contrast family: which rows it reads, the relative scale and the
sideways dodge of the series."""

import polars as pl
import pytest
import yaml

from ews_eval.extras.plotting.make_over_time import collect, dodge_shares, on_scale

FAMILY = "mean_vs_triage_over_time"


def write_contrasts(root, endpoint, stamp, dataset_name="mc_med"):
    run_dir = root / "pred_util" / endpoint / stamp
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"dataset": {"name": dataset_name}}))
    rows = []
    for ews_model in ("NEWS", "MEWS"):
        for metric in ("auprc", "auroc"):
            for offset in (5, 10):
                rows.append(
                    {
                        "family": FAMILY,
                        "ews_model": ews_model,
                        "metric": metric,
                        "offset_min": offset,
                        "n": 100,
                        "n_pos": 10,
                        "value_a": 0.3,
                        "value_b": 0.2,
                        "diff": 0.1,
                        "diff_lo": 0.05,
                        "diff_hi": 0.15,
                        "p_holm": 0.01,
                        "reject": True,
                    }
                )
    rows.append({**rows[0], "family": "other_family"})
    pl.DataFrame(rows).write_parquet(run_dir / "contrasts.parquet")
    return run_dir


def test_collect_keeps_family_metric_and_ews_of_the_newest_run_per_endpoint(tmp_path):
    root = tmp_path / "mcmed_full_run"
    write_contrasts(root, "icu_30min", "20261101_000000")
    newest = write_contrasts(root, "icu_30min", "20261102_000000")
    write_contrasts(root, "mortality_48h_30min", "20261101_000000")
    rows = collect(
        [root],
        endpoints=["mortality_48h_30min", "icu_30min", "mimic_icu"],
        family=FAMILY,
        metric="auprc",
        ews_models=["NEWS"],
    )
    assert rows["dataset"].unique().to_list() == ["MC-MED"]
    assert sorted(rows["endpoint"].unique().to_list()) == ["icu", "mortality"]
    assert rows["ews_model"].unique().to_list() == ["NEWS"]
    assert rows.height == 4  # two endpoints x two offsets
    assert str(newest) in rows["run_dir"].to_list()


def test_relative_scale_divides_estimate_and_interval_by_the_reference_arm():
    rows = pl.DataFrame(
        {
            "value_b": [0.2],
            "diff": [0.1],
            "diff_lo": [0.05],
            "diff_hi": [0.15],
        }
    )
    relative = on_scale(rows, "relative")
    assert relative["value"].to_list() == pytest.approx([50.0])
    assert relative["value_lo"].to_list() == pytest.approx([25.0])
    assert relative["value_hi"].to_list() == pytest.approx([75.0])
    absolute = on_scale(rows, "absolute")
    assert absolute["value"].to_list() == [0.1]


def test_the_series_of_one_t_spread_over_three_tenths_of_the_t_step():
    assert dodge_shares(3) == pytest.approx([-0.15, 0.0, 0.15])
    assert dodge_shares(4) == pytest.approx([-0.15, -0.05, 0.05, 0.15])
    assert dodge_shares(1) == [0.0]
