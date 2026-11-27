"""
Stage C: turn the metrics Stage B produced into something readable.

Three kinds of run, one command - which one is in front of it is read off the run
directory rather than asked for:

  metrics.parquet        Stage B-evaluate, the clinical run. One self-contained `report.html`
                         where every dimension is a dropdown and the curves redraw
                         client-side, plus the full-trajectory summary table as CSV.
                         With a `contrasts.parquet` next to it, the page gains the
                         paired-contrasts section and the tests are written as
                         `summary_contrasts.csv`.
  tech_metrics.parquet   Stage B-tech, the reconstruction-error run. The same kind of page,
                         but a heatmap grid rather than curves - a tech run has no time axis
                         - plus the score errors per arm as CSV.
  slice_metrics.parquet  Stage B-slices, the clinical metrics per slice of the cohort at one
                         offset. A forest page - slice levels down, one series per repair
                         strategy - plus the level table and the largest repair x slice
                         interactions as CSV.

All write `report.html` next to the metrics they came from; none needs a server.

`python ews_eval/make_report.py --run outputs/runs/dev_test/pred_util/mortality_48h/20260818_095516`
`python ews_eval/make_report.py --run outputs/runs/dev_test/tech/20260820_163645`
`python ews_eval/make_report.py --run outputs/runs/dev_test/slices/icu/20260911_101500`
"""
import argparse
import webbrowser
from pathlib import Path

import polars as pl

from ews_eval.contract import OFFSET_COL
from ews_eval.evaluation.technical_error import TARGET_COL
from ews_eval.report.contrasts import contrast_table
from ews_eval.report.html import build_report
from ews_eval.report.runs import (
    dimension_values,
    load_metrics,
    load_run,
    max_offset_table,
)
from ews_eval.report.slices import (
    RANK_METRIC as SLICE_RANK_METRIC,
    SLICE_MARKER,
    SLICE_METRICS,
    interaction_table,
    level_differences,
    load_slice_metrics,
    load_slice_run,
    slice_deltas,
    slice_levels_table,
)
from ews_eval.report.slices_html import build_slice_report
from ews_eval.report.tech import (
    ARM_COLS,
    RANK_METRIC,
    arm_order,
    arm_ranking,
    load_tech_metrics,
    load_tech_run,
    summary_table,
    target_order,
)
from ews_eval.report.tech import dimension_values as tech_dimension_values
from ews_eval.report.tech_html import build_tech_report
from ews_eval.stage_a_compute import DEFAULT_RUNS_DIR

CLINICAL_METRICS = "metrics.parquet"
TECH_METRICS = "tech_metrics.parquet"

# What tells the frames apart when a bare parquet is passed instead of a run directory: a
# tech row is one (target, reference, level) cell, a clinical row is one point on a curve,
# a slice row is a clinical row of one slice level. The slice marker is checked first,
# because a slice row carries the offset column as well.
TECH_MARKER = TARGET_COL
CLINICAL_MARKER = OFFSET_COL

# run kind -> (metrics file in a run directory, how it is described)
RUN_KINDS = {
    "slices": (SLICE_METRICS, "slice-based clinical utility"),
    "tech": (TECH_METRICS, "technical error"),
    "clinical": (CLINICAL_METRICS, "clinical utility"),
}


def _metrics_kind(path: Path) -> str:
    """Which stage wrote this parquet, read off its schema rather than its filename."""
    if not path.exists():
        raise SystemExit(f"No metrics at {path}.")
    columns = pl.scan_parquet(path).collect_schema().names()
    if SLICE_MARKER in columns:
        return "slices"
    if TECH_MARKER in columns:
        return "tech"
    if CLINICAL_MARKER in columns:
        return "clinical"
    raise SystemExit(
        f"{path} carries none of {SLICE_MARKER!r}, {TECH_MARKER!r} or {CLINICAL_MARKER!r}, "
        f"so it is not a Stage B metrics file."
    )


def _run_kind(run_dir: Path) -> str:
    """Which stage wrote this run directory - no directory holds more than one kind."""
    for kind, (filename, _) in RUN_KINDS.items():
        if (run_dir / filename).exists():
            return kind
    raise SystemExit(
        f"{run_dir} holds none of {', '.join(f for f, _ in RUN_KINDS.values())} - run "
        f"stage_b_evaluate.py, stage_b_tech.py or stage_b_slices.py for this config first."
    )


def clinical_report(metrics: pl.DataFrame, context: dict, out_dir: Path) -> Path:
    """The clinical-utility page: curves over the offset, plus the full-trajectory table."""
    values = dimension_values(metrics)
    for dim, options in values.items():
        print(f"  {dim:<20} {options}")

    # Comparison 4: the whole trajectory, so the last offset with no rolling window.
    # A run configured without the expanding window cannot answer it - say so, but still
    # write the report, which does not depend on that slice.
    try:
        summary = max_offset_table(metrics)
    except SystemExit as missing:
        print(f"\nSummary: skipped - {missing}")
    else:
        (out_dir / "summary_max_offset.csv").write_text(summary.write_csv())
        print(f"\nSummary: {summary.height:,} rows at offset "
              f"{summary[OFFSET_COL][0]} min, expanding window "
              f"-> {out_dir / 'summary_max_offset.csv'}")

        # `max_offset_table` is already sorted by AUPRC - AUROC never picks a winner here,
        # because at a prevalence near 0.0013 it mostly reports how easy the case mix is.
        best = summary.drop_nulls("auprc")
        if best.height:
            top = best.row(0, named=True)
            print(f"  best AUPRC {top['auprc']:.5f} = {top['auprc_lift']:.1f}x the "
                  f"{top['prevalence']:.5f} baseline ({top['ews_model']}, mask {top['mask_id']}, "
                  f"imputation {top['imputation_strategy']}, gaps {top['gap_strategy']}, "
                  f"{top['score_kind']} {top['aggregation']})")
            ppv = top["ppv_at_fixed_sens"]
            if ppv:
                print(f"    at that operating point: Sp {top['spec_at_fixed_sens']:.3f}, "
                      f"PPV {ppv:.5f} ({1 / ppv:.0f} flagged per true case), "
                      f"AUROC {top['auroc']:.4f}")
            ceiling = top["pt_max"]
            # no cutoff when no threshold beats treat-all, e.g. at a prevalence above p_t
            if ceiling and top["nb_threshold"] is not None:
                print(f"    net benefit {top['net_benefit']:.6f} "
                      f"({top['net_benefit_std']:.3f} standardised, treat-all "
                      f"{top['net_benefit_all']:.6f}) at cutoff {top['nb_threshold']:g}")
                print(f"    useful only below p_t={ceiling:.5f} - i.e. if one true case is "
                      f"worth more than {(1 - ceiling) / ceiling:.0f} false alarms")
                print(f"    that ceiling is {top['pt_max_lift']:.1f}x the base rate "
                      f"{top['prevalence']:.5f} - the part of it the score earned")

    contrasts = context.get("contrasts")
    if contrasts is not None:
        table = contrast_table(contrasts)
        (out_dir / "summary_contrasts.csv").write_text(table.write_csv())
        print(f"\nContrasts: {table.height} tests -> {out_dir / 'summary_contrasts.csv'}")
        metric = next((c[:-5] for c in table.columns if c.endswith("_diff")), None)
        for record in table.iter_rows(named=True):
            verdict = "rejected" if record["reject"] else "-" if record["reject"] is None else "not rejected"
            # 0: no draw on the far side of zero - all that is known is p < 2 / draws
            p_holm = (f"< {2 / record['draws']:.0e}" if record["p_holm"] == 0
                      else _f(record["p_holm"], 4))
            print(f"  {record['ews_model']:<6} {record['family']:<32} {record['level']:<20} "
                  f"T={record[OFFSET_COL]:<3} {metric} {_f(record[f'{metric}_diff'], 4, signed=True)} "
                  f"[{_f(record[f'{metric}_lo'], 4, signed=True)}, {_f(record[f'{metric}_hi'], 4, signed=True)}]  "
                  f"Holm p {p_holm}  {verdict}")

    report_path = out_dir / "report.html"
    report_path.write_text(
        build_report(metrics, values, context, title=context.get("run", "ews_eval"),
                     contrasts=contrasts)
    )
    return report_path


def _f(value: float | None, precision: int = 3, signed: bool = False) -> str:
    if value is None:
        return "  null"
    return f"{value:{'+' if signed else ''}.{precision}f}"


def tech_report(metrics: pl.DataFrame, context: dict, out_dir: Path) -> Path:
    """The reconstruction-error page: the (arm x target) grid, plus the score summary.

    The summary - what each arm cost the score, per EWS and mask - is the part that goes in
    a paper, so it is written as CSV the same way the clinical summary is - the HTML is for
    reading the grid, not for citing. The arm ranking over it is only printed.
    """
    values = tech_dimension_values(metrics)
    for dim, options in values.items():
        print(f"  {dim:<20} {options}")

    params, scores = target_order(metrics)
    print(f"  {'targets':<20} {params} + {scores}")
    print(f"  {'arms':<20} {arm_order(metrics)}")

    summary = summary_table(metrics)
    (out_dir / "summary_tech.csv").write_text(summary.write_csv())
    print(f"\nSummary: {summary.height:,} rows, row level x score targets "
          f"-> {out_dir / 'summary_tech.csv'}")

    # The headline: one line per arm, averaged over the (ews x mask) combinations, because
    # which arm wins should not depend on which mask you happen to be looking at.
    ranking = arm_ranking(metrics)
    if ranking.height:
        combinations = ranking["n_combinations"].max()
        print(f"  arms by mean MAE on `total` (row level, vs unimputed, over "
              f"{combinations} ews x mask combinations):")
        for record in ranking.iter_rows(named=True):
            arm = " / ".join(str(record[col]) for col in ARM_COLS)
            print(f"    {arm:<28} mae {_f(record[RANK_METRIC])}  "
                  f"(worst {_f(record['mae_max'])})  "
                  f"bias {_f(record['bias'], signed=True)}  "
                  f"cov {_f(record['coverage'])}")
    else:
        print("  no `total` at the row level against the unimputed reference - "
              "nothing to rank.")

    report_path = out_dir / "report.html"
    report_path.write_text(
        build_tech_report(metrics, values, context, title=context.get("run", "ews_eval"))
    )
    return report_path


def slice_report(metrics: pl.DataFrame, context: dict, out_dir: Path) -> Path:
    """The slice page: levels per slice variable, plus the level and interaction tables.

    The interaction table is the headline of the imputation question - where a repair
    strategy buys more (or less) than it does on the whole population - so it is the one
    printed. Its entries are point estimates; see report.slices for why no interval.
    """
    levels = slice_levels_table(metrics)
    (out_dir / "summary_slices.csv").write_text(levels.write_csv())
    print(f"\nLevels: {levels.height:,} rows -> {out_dir / 'summary_slices.csv'}")

    # each level against its variable's reference level, with the CI of the difference
    differences = level_differences(metrics, context.get("reference_levels"))
    (out_dir / "summary_slice_differences.csv").write_text(differences.write_csv())
    print(
        f"Level differences: {differences.height:,} rows "
        f"-> {out_dir / 'summary_slice_differences.csv'}"
    )

    interactions = interaction_table(slice_deltas(metrics))
    (out_dir / "summary_slice_deltas.csv").write_text(interactions.write_csv())
    print(f"Interactions: {interactions.height:,} rows -> {out_dir / 'summary_slice_deltas.csv'}")

    if interactions.height:
        print(f"  largest repair x slice interactions on {SLICE_RANK_METRIC} "
              f"(gain in the level - gain overall):")
        for record in interactions.head(10).iter_rows(named=True):
            arm = f"{record['imputation_strategy']} / {record['gap_strategy']}"
            score = f"{record['ews_model']} {record['score_kind']} {record['aggregation']}"
            print(f"    {record['interaction']:+.3f}  {arm:<28} {score:<20} "
                  f"{record['slice_var']} = {record['slice_level']}  "
                  f"(gain {record['gain_in_level']:+.3f} vs {record['gain_overall']:+.3f} overall, "
                  f"{record['n_pos']:,} positives)")
    else:
        print("  no repair arm next to an unrepaired one - nothing to contrast.")

    report_path = out_dir / "report.html"
    report_path.write_text(
        build_slice_report(metrics, context, title=context.get("run", "ews_eval"))
    )
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Run Stage C of ews_eval")
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help=f"Run directory holding metrics.parquet, tech_metrics.parquet or "
             f"slice_metrics.parquet (e.g. {DEFAULT_RUNS_DIR}/<config>/pred_util/<eval>/<ts>)"
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default=None,
        help="A bare metrics parquet instead of a run directory (no run context in the header)"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Where the report is written (default: the run directory, or the parquet's directory)"
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the report in a browser once it is written"
    )
    args = parser.parse_args()

    if bool(args.run) == bool(args.metrics):
        raise SystemExit("Pass exactly one of --run or --metrics.")

    # Which stage wrote the run decides which report is built - every kind is the same
    # command with the same flags.
    run_loaders = {"clinical": load_run, "tech": load_tech_run, "slices": load_slice_run}
    metrics_loaders = {"clinical": load_metrics, "tech": load_tech_metrics,
                       "slices": load_slice_metrics}
    if args.run:
        source = Path(args.run)
        if not source.is_dir():
            raise SystemExit(f"{source} is not a directory.")
        kind = _run_kind(source)
        metrics, context = run_loaders[kind](source)
    else:
        source = Path(args.metrics)
        kind = _metrics_kind(source)
        metrics = metrics_loaders[kind](source)
        context = {"run": source.parent.name}

    out_dir = Path(args.out_dir) if args.out_dir else (
        source if source.is_dir() else source.parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Metrics: {metrics.height:,} rows from {source} ({RUN_KINDS[kind][1]})")

    build = {"clinical": clinical_report, "tech": tech_report, "slices": slice_report}[kind]
    report_path = build(metrics, context, out_dir)
    print(f"Report: {report_path} ({report_path.stat().st_size / 1e6:.1f} MB, opens offline)")

    if args.open:
        webbrowser.open(report_path.resolve().as_uri())


if __name__ == "__main__":
    pl.Config.set_tbl_cols(100)
    pl.Config.set_tbl_rows(100)
    main()
