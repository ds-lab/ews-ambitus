"""Finding Stage B runs and naming them: the helpers every module under `ews_eval.extras` shares.

A run root is `outputs/runs/<config>`; under it Stage B writes
`pred_util/<endpoint>/<timestamp>/` with `metrics.parquet` and, when the eval config has a
`contrasts` block, `contrasts.parquet`. Nothing here imports matplotlib, so the modules that
only compute can use it without pulling in a plotting backend.
"""

import json
import os
from pathlib import Path

import yaml

from ews_eval.report.contrasts import CONTRASTS_FILE
from ews_eval.stage_a_compute import DEFAULT_RUNS_DIR

PRED_UTIL = "pred_util"
METRICS_FILE = "metrics.parquet"
DEFAULT_COMPARISONS_DIR = os.path.join("outputs", "comparisons")

# The column names are the vocabulary of the pipeline; a figure caption is not. Falls back
# to a title-cased stem, so an endpoint or dataset neither map has seen yet still plots.
ENDPOINT_LABELS = {
    "mortality_48h": "48h Mortality",
    "mortality_48h_30min": "48h Mortality",
    # the _no_ca names are runs from before ca_mode covered every endpoint
    "mortality_48h_30min_no_ca": "48h Mortality (no CA)",
    "mortality_48h_30min_ca": "48h Mortality (CA only)",
    "icu": "ICU Admission",
    "icu_30min": "ICU Admission",
    "icd10_sepsis": "ICD-10 Sepsis",
    "icd10_sepsis_30min": "ICD-10 Sepsis",
    "mortality_48h_15min": "48h Mortality",
    "mortality_48h_15min_no_ca": "48h Mortality (no CA)",
    "icu_15min": "ICU Admission",
    "icd10_sepsis_15min": "ICD-10 Sepsis",
    "mimic_mortality_48h": "48h Mortality",
    "mimic_icu": "ICU Admission",
    "mimic_icd10_sepsis": "ICD-10 Sepsis",
}
DATASET_LABELS = {
    "mc_med": "MC-MED (ED)",
    "nemsis": "NEMSIS (EMS)",
    "mimic_iv_ed": "MIMIC-IV-ED (ED)",
}
# One endpoint name stands for different patients per dataset: the shared 1-min eval configs
# drop the cardiac-arrest patients where the source times an arrest (NEMSIS) and keep
# everyone where it does not, so the dataset label says which population a run evaluated.
CA_MODE_NOTES = {"no_ca": "no CA", "ca": "CA only"}
# The datasets whose runs were split by cardiac arrest. Their loaders are not part of this
# repository, so this is a list of names rather than a check on the loader.
CA_FLAG_DATASETS = {"nemsis"}
# The three kinds of endpoint, in the order figures and tables walk them. Each dataset names
# its endpoints differently (`mortality_48h_30min`, `mimic_mortality_48h`); the kind is
# what lines them up across datasets.
ENDPOINT_KINDS = ["mortality", "sepsis", "icu"]


def label_for(mapping: dict[str, str], key: str) -> str:
    """A pipeline vocabulary word, made presentable - falls back to the word itself."""
    return mapping.get(key, key.replace("_", " ").title())


def dataset_label_for(name: str, ca_mode: str = "all") -> str:
    """The dataset's label, plus the cardiac-arrest restriction where `ca_mode` took effect.

    `NEMSIS (EMS)` with `no_ca` becomes `NEMSIS (EMS, no CA)`; MC-MED with `no_ca` stays
    `MC-MED (ED)` - it records no arrest timing, so nobody was dropped.
    """
    label = label_for(DATASET_LABELS, name)
    note = CA_MODE_NOTES.get(ca_mode) if name in CA_FLAG_DATASETS else None
    if note is None:
        return label
    return f"{label[:-1]}, {note})" if label.endswith(")") else f"{label} ({note})"


def pred_util_dir(root: str | Path) -> Path:
    """The `pred_util` level of a run root, whether or not it was already named."""
    root = Path(root)
    directory = root if root.name == PRED_UTIL else root / PRED_UTIL
    if not directory.is_dir():
        raise SystemExit(
            f"{root} holds no '{PRED_UTIL}' directory - pass a run root like "
            f"{DEFAULT_RUNS_DIR}/<config>, or its {PRED_UTIL} level, and run "
            f"stage_b_evaluate.py for it first."
        )
    return directory


def newest_run(endpoint_dir: Path, required: str = METRICS_FILE) -> Path | None:
    """The latest timestamped run under one endpoint, or None if none carries `required`.

    A run timestamp is big-endian and zero-padded, so lexical order is chronological order -
    unlike mtime, that also survives a copy of the outputs tree. A crashed Stage B leaves its
    directory behind (`make_run_dir` creates it before any work runs), so a leaf only counts
    once its `metrics.parquet` (or the file named by `required`, e.g. a Stage C summary)
    actually exists.
    """
    candidates = sorted(p for p in endpoint_dir.iterdir() if p.is_dir() and (p / required).exists())
    return candidates[-1] if candidates else None


def comparison_dir(roots: list[str], out_dir: str | None) -> Path:
    """Where a comparison lands: one directory per *set of runs*, named after them.

    The runs compared are the one thing every figure in a directory has in common, so they
    name it; everything that varies between figures goes in the filename instead (see
    `figure_stem`). A timestamped directory per invocation would be the other choice, but it
    buries one figure per folder behind a name that says nothing about what is inside, and a
    figure here is reproducible from its run directories anyway. Sorted, so the directory
    does not depend on the order the roots were typed in.
    """
    if out_dir is not None:
        return Path(out_dir)
    return Path(DEFAULT_COMPARISONS_DIR) / "+".join(sorted(Path(r).name for r in roots))


def update_manifest(out_dir: Path, stem: str, entry: dict) -> Path:
    """Record this figure in the directory's manifest, keeping the entries already there.

    One manifest per directory rather than per figure, keyed by stem: the directory holds
    many slices now, and each needs its own provenance - including which run directories it
    was built from, since re-running Stage B changes what "newest" resolves to without
    changing this directory's name.
    """
    path = out_dir / "manifest.json"
    figures = json.loads(path.read_text()) if path.exists() else {}
    figures[stem] = entry
    path.write_text(json.dumps(figures, indent=2, sort_keys=True))
    return path


def newest_contrasts(root: str | Path, endpoint: str) -> Path:
    """The latest run of `endpoint` under a run root that wrote paired contrasts."""
    endpoint_dir = pred_util_dir(root) / endpoint
    candidates = (
        sorted(
            run_dir
            for run_dir in endpoint_dir.iterdir()
            if run_dir.is_dir() and (run_dir / CONTRASTS_FILE).exists()
        )
        if endpoint_dir.is_dir()
        else []
    )
    if not candidates:
        raise SystemExit(
            f"No run under {endpoint_dir} carries a {CONTRASTS_FILE} - run stage_b_evaluate.py "
            f"with an eval config that has a `contrasts` block first."
        )
    return candidates[-1]


def dataset_label(run_dir: Path) -> str:
    config = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    name = (config.get("dataset") or {}).get("name") or run_dir.parents[2].name
    eval_config_path = run_dir / "eval_config.yaml"
    eval_config = {}
    if eval_config_path.exists():
        eval_config = yaml.safe_load(eval_config_path.read_text()) or {}
    label_cfg = (eval_config.get("evaluation") or {}).get("label") or {}
    return dataset_label_for(name, label_cfg.get("ca_mode", "all"))


def short_dataset_label(run_dir: Path) -> str:
    """The bare dataset name of a run (`NEMSIS`, `MC-MED`), from the config it ran with.

    `DATASET_LABELS` carries the care setting in parentheses; panel titles that already sit
    under a figure about one setting drop it.
    """
    config = yaml.safe_load((Path(run_dir) / "config.yaml").read_text()) or {}
    name = (config.get("dataset") or {}).get("name") or Path(run_dir).name
    return label_for(DATASET_LABELS, name).split(" (")[0]


def endpoint_kind(endpoint: str) -> str:
    """mortality, sepsis or icu - which kind of endpoint a run's endpoint name stands for."""
    kind = next((kind for kind in ENDPOINT_KINDS if kind in endpoint), None)
    if kind is None:
        raise SystemExit(f"Endpoint {endpoint!r} names none of {ENDPOINT_KINDS}.")
    return kind
