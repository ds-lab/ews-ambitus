"""Distinct analysed encounters per dataset: the union over endpoints of the labelled
encounters whose trajectory reaches T_max.

Every endpoint has its own labelled cohort, so the sum over endpoints counts an encounter
once per endpoint it is labelled for. This reads, for the newest Stage B run of each endpoint,
the cohort and labels the run used (`manifest.json`), applies the same reaching-T_max rule as
Stage B (`slice_population`) and checks the count against the run's own flow. Prints only.

`uv run python -m ews_eval.extras.distinct_encounters outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --endpoints mortality_48h_30min icu_30min icd10_sepsis_30min`
`uv run python -m ews_eval.extras.distinct_encounters outputs/runs/mimic_ed_full_run --endpoints mimic_mortality_48h mimic_icu mimic_icd10_sepsis`
"""

import argparse
import json
from pathlib import Path

import polars as pl

from ews_eval.data.contract import CLOCK_COL, ID_COL
from ews_eval.evaluation.slicing import slice_population
from ews_eval.extras.runs import newest_run, pred_util_dir


def analysed_ids(run_dir: Path) -> pl.Series:
    """The labelled encounters of one Stage B run that reach its largest offset."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    t_max = manifest["offsets"][-1]
    cohort = pl.read_parquet(manifest["cohort"]["path"], columns=[ID_COL, CLOCK_COL])
    labels = pl.read_parquet(manifest["labels"]["path"])
    population = slice_population(cohort, labels, t_max)
    expected = manifest["flow"][-1]["patients"]
    if population.height != expected:
        raise SystemExit(
            f"{run_dir}: {population.height:,} encounters reach T_max = {t_max}, but the run's "
            f"flow reports {expected:,} - the cached cohort or labels changed since."
        )
    return population[ID_COL]


def distinct_encounters(root: Path, endpoints: list[str]) -> tuple[dict[str, int], int]:
    """Analysed encounters per endpoint of one run root, and their union."""
    per_endpoint = {}
    ids = []
    for endpoint in endpoints:
        endpoint_dir = pred_util_dir(root) / endpoint
        if not endpoint_dir.is_dir():
            continue
        run_dir = newest_run(endpoint_dir)
        if run_dir is None:
            raise SystemExit(f"No run under {endpoint_dir} carries metrics - run Stage B first.")
        endpoint_ids = analysed_ids(run_dir)
        per_endpoint[endpoint] = endpoint_ids.len()
        ids.append(endpoint_ids)
    distinct = pl.concat(ids).n_unique() if ids else 0
    return per_endpoint, distinct


def main() -> None:
    parser = argparse.ArgumentParser(description="Distinct analysed encounters per run root")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Run roots, e.g. outputs/runs/nemsis_full_run",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        required=True,
        help="Endpoints to unite; a run root without one of them skips it",
    )
    args = parser.parse_args()
    total = 0
    for root in args.runs:
        per_endpoint, distinct = distinct_encounters(Path(root), args.endpoints)
        for endpoint, count in per_endpoint.items():
            print(f"  {Path(root).name:20s} {endpoint:22s} {count:>9,} analysed")
        print(
            f"{Path(root).name:20s} distinct analysed encounters: {distinct:,}  "
            f"(sum of endpoints: {sum(per_endpoint.values()):,})\n"
        )
        total += distinct
    print(f"All run roots: {total:,} distinct analysed encounters")


if __name__ == "__main__":
    main()
