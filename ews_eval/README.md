# ews-ambitus

_ambitus (Latin: extent; in music, the range between a melody's lowest and highest note)_

`ews-ambitus` scores cohorts with the early warning scores (EWS) of
[earlywarn](https://github.com/ds-lab/earlywarn) and asks three questions of them:

- **How well do they work, and where?** The same scores on a prehospital (NEMSIS) and two
  emergency-department cohorts (MC-MED, MIMIC-IV-ED), against several endpoints - ICU admission,
  short-term mortality, sepsis.
- **What does the trajectory add?** A score is computed on every grid slot of a trajectory, and
  Stage B aggregates it over time (mean, max, min, span, ewm, ...) at a range of offsets T after
  the first contact. Set against the single initial assessment (the triage baseline), that shows
  what repeated measurement buys and how early.
- **Do they still work when vitals are missing?** Stage A masking knocks holes into the same cohort in
  controlled ways, repairs them with imputation and gap strategies, and Stage B compares what
  comes out.

| Stage | Does | Writes |
|---|---|---|
| `stage_a_compute` | loads the cohort, applies masks and imputation, scores every (ews × mask × imputation × gap) combination | content-addressed parquets in `outputs/cache/` |
| `stage_b_evaluate` | joins the scores to labels, cuts prediction windows, computes clinical metrics | `metrics.parquet` in a run directory |
| `stage_b_tech` | reconstruction error of the ablations against the unmasked reference | `tech_metrics.parquet` |
| `stage_b_slices` | the clinical metrics per slice of the cohort - missingness per vital, age, sex, trajectory length - at one offset | `slice_metrics.parquet` |
| `make_report` | a self-contained HTML report, plus the summary table as CSV | `report.html` |

Everything is cached by a hash of the config that produced it, so re-running a config with one
knob changed only recomputes what that knob touches.

Off to the side, `missingness_analysis` describes how a cohort is *already* missing - the pattern
the masks in Stage A are meant to imitate - from Stage A's cohort and Stage B's labels in the cache.
Its `missingness_shift.csv` tests per vital, the share of grid slots up to
T_max without an observation, positive against negative encounters - the mean share per group in
percent, Mann-Whitney U with Holm over the vitals, and Cliff's delta (positive = more missing in
positives) with its analytic 95% CI.
Everything that reads finished runs rather than producing them lives in [extras/](extras/),
the figures among it in [extras/plotting/](extras/plotting/); [extras/README.md](extras/README.md)
lists every module with a command.
`extras.plotting.make_comparison` reads several Stage B run roots at once, typically one per dataset, and draws
grouped-bar figures into `outputs/comparisons/` (`--help` lists the modes and slices).
`extras.make_baseline_range` reads the same run roots and writes `baseline_range.csv` there: the
Baseline Range, the spread (max - min) of AUPRC, AUPRC lift and AUROC over the missing-data
handling configurations, per EWS, aggregation and T. It covers two sets - `all` (no handling, the
three imputations, the normalized score, assume-worst, assume-row-worst) and `without_gap` (the
same without the two gap strategies). Complete case stands beside it for comparison and never
enters the span, since it scores a smaller cohort.
`extras.make_range_ci` puts a paired-bootstrap 95% interval on the NEWS ranges at T_max: R_h (the mean
over no handling, the three imputations and normalization), R_{a,h} (triage, latest, max, mean
and ewm over the same strategies) and best arm - triage. Stage B keeps no per-patient values, so it
rebuilds the arms from the cache by the hashes in each run's manifest and checks their AUROC
against the run's `metrics.parquet`; it writes `baseline_range_ci.csv` next to `baseline_range.csv`.
From the same draws it adds a null reference (95th percentile of the range of the centred arms:
what noise alone produces among equally good arms) and the fixed contrast of the two end arms.

```
ews_eval/
  data/         the column contract, the parquet loader and the gridding
  scoring/      masking and earlywarn scoring (Stage A)
  evaluation/   windows, metrics, triage, slices, technical error, completeness (Stage B)
  report/       report data layer and the HTML pages (make_report)
  cache.py      the cache keys
  extras/       analyses across finished runs; extras/plotting/ the figures (extras/README.md)
  stage_*.py, make_report.py, missingness_analysis.py, prune_cache.py   the entry points
```

## Running

The pipeline runs on any cohort that meets the column contract - see *Using your own dataset*
below. Copy [configs/example_parquet.yaml](configs/example_parquet.yaml) and
[configs/eval/example_parquet_label.yaml](configs/eval/example_parquet_label.yaml) and point their
`path`s at your files; `<config>` below is the config's file name without `.yaml`.

```bash
uv sync

# Stage A: cohort, masks, scores
uv run python -m ews_eval.stage_a_compute --yaml ews_eval/configs/example_parquet.yaml
uv run python -m ews_eval.stage_a_compute --yaml ews_eval/configs/example_parquet.yaml --dry-run   # what would be computed vs reused

# Stage B: clinical metrics, slices, reconstruction error
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/example_parquet.yaml --eval ews_eval/configs/eval/example_parquet_label.yaml
uv run python -m ews_eval.stage_b_slices   --yaml ews_eval/configs/example_parquet.yaml --eval ews_eval/configs/eval/example_parquet_label.yaml
uv run python -m ews_eval.stage_b_tech     --yaml ews_eval/configs/example_parquet.yaml

# reports - one command for every kind of run
uv run python -m ews_eval.make_report --run outputs/runs/<config>/pred_util/<eval>/<timestamp> --open
uv run python -m ews_eval.make_report --run outputs/runs/<config>/slices/<eval>/<timestamp>
uv run python -m ews_eval.make_report --run outputs/runs/<config>/tech/<timestamp>

# off to the side
uv run python -m ews_eval.missingness_analysis --yaml ews_eval/configs/example_parquet.yaml --eval ews_eval/configs/eval/example_parquet_label.yaml
uv run python -m ews_eval.prune_cache            # list cache entries no config can still reach
uv run python -m ews_eval.prune_cache --delete   # and remove them
```

Across several finished runs, typically one run root per dataset (more in [extras/README.md](extras/README.md)):

```bash
uv run python -m ews_eval.extras.plotting.make_comparison outputs/runs/mcmed_full_run outputs/runs/nemsis_full_run --metric auprc_lift --offset 30 --endpoints mortality_48h_30min icu_30min icd10_sepsis_30min
uv run python -m ews_eval.extras.plotting.make_comparison outputs/runs/mcmed_full_run outputs/runs/nemsis_full_run --mode datasets
uv run python -m ews_eval.extras.make_baseline_range outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run
```

Useful flags on the stages: `--dry-run`, `--force` (ignore the cache), `--cache-dir` / `--runs-dir` (move the outputs),
and on Stage A `--ews NEWS` to split one config over parallel processes.

Every stage writes its record under `outputs/runs/` as `<config>/<kind>/[<eval>/]<timestamp>`:

```
outputs/runs/mcmed_full_run/
  compute/20260831_121054/                 stage_a_compute
  tech/20260826_114617/                    stage_b_tech
  pred_util/icu/20260825_160805/           stage_b_evaluate
  slices/mortality_48h/20260911_100303/    stage_b_slices
  missingness/icd10_sepsis/20260828_144026/
```

The eval level is there only for the stages that take an `--eval`. The leaf is a bare timestamp,
so the run names itself in `manifest.json` under `run` and the report header reads it from there.


The numbers for a flow diagram live in the manifests. Stage A's `cohort_flow` lists every step
of the cohort loader with its patient and row count (`patients`, `rows`, `step`). Stage B's
`label_flow` continues it with the label loader's steps, and its `flow` (`step`, `patients`,
`positives`) ends it: the cohort, its labelled patients and those reaching T_max (`reaching_end`,
the population of the contrasts and the baseline range).

`make_report` reads the kind of run off the directory: a clinical run becomes curves over the
offset plus `summary_max_offset.csv`; a tech run a grid of heatmaps (one row per repair strategy,
one column per masked parameter) plus `summary_tech.csv`; a slice run a forest page plus
`summary_slices.csv`, `summary_slice_differences.csv` and `summary_slice_deltas.csv`.

## The config

One YAML per experiment (e.g. [configs/mcmed_full_run.yaml](configs/mcmed_full_run.yaml)): a
`dataset` block saying where the cohort comes from and how to shape it, then the pipeline axes -
`ews_models`, `masks`, `imputation_strategies`, `gap_strategies`. Stage A crosses those axes and
computes every combination. A top-level `min_positives` replaces the eval config's gate (default
100): set it to 1 for a small sample that holds too few positives for it.

The evaluation lives in a *second* file under [configs/eval/](configs/eval/), passed as `--eval`.
It holds the label definition, the aggregations and window sizes, the operating points, the
bootstrap and the slices. The two are split on purpose:

- **An eval config is dataset-independent.** It names an endpoint (`icu`, `mortality`, `icd10`),
  not a source column, so one eval config runs against every cohort whose label loader can answer
  that endpoint - see *Endpoints* below. One cohort config in turn is evaluated against as many
  endpoints as its dataset supports, without re-running Stage A.
- **The endpoint must not influence the cohort.** Which outcome you evaluate against is a Stage B
  choice; Stage A's scores are cached without it.

## What T and a window mean

The grid starts at each patient's first reading of a vital some EWS scores (sbp, hr, o2sat, rr,
avpu, gcs, temp - `contract.EWS_VITAL_COLS`), t0; a row carrying only dbp, etCO2 or glucose
neither starts nor ends a trajectory nor counts as a timepoint. A slot is named by its *end*: on a
1-minute grid, slot t0+5 holds the readings in (t0+4, t0+5]. So the score at offset T sees exactly
what was recorded in the first T minutes - never a reading from after T - and T=0 is the first
documented vitals set alone (evaluate T=1 for "the first minute"). A window `15m` is (T-15, T],
the readings of the last 15 minutes. An offset between two slots (T=45 on MIMIC's 30-minute grid)
sees the slots up to the last one that ended, so a coarse grid delays a reading, never looks ahead.
`ewm` is the exception: it smooths by its half-life alone, and its window label changes nothing.
`meanmax` is the average of `mean` and `max` over the same window, on the score's own scale.

## Same patients in every comparison

Masking, imputation and gap strategies blank values but never drop a row, so every combination
slices the same (patient, offset) windows. `evaluation.missing_score` decides what a window
*without* a score (a 15-minute window with nothing in it, a gap left open) counts as:

| | patients | reads as |
|---|---|---|
| `"no_alarm"` (default) | every patient, in every column | missing score = no alert: ranked below every real score, so only the "alarm everyone" threshold reaches it. The label is untouched - an unscored case is a miss. `thresh_at_*` is null where an operating point needs that last bucket |
| `"drop"` | the patients the column has a score for | the score among the patients it covers - a sensitivity analysis |

`coverage` is the share of windows that *had* a score in both modes. Stage B prints a warning if
the number of patients per (cohort, offset) ever differs between combinations; the `full` mask arm
is exempt, it keeps complete-case patients only by design.

A gap strategy (`assume-normal`, `assume-worst`, `assume-row-worst`) fills the missing parameters of
a row with at least one measured vital of the ruleset. A grid row with none of them stays unscored,
as without a gap strategy - otherwise every empty minute would count as normal or as the worst
score, and on a 1-minute EMS grid ~75% of rows are empty.

### Triage baseline

`evaluation.triage_baseline: true` (default) adds one arm per EWS: at each offset T, the first
recorded value of every vital the ruleset reads within [t0, t0+T], scored once - the initial
assessment, as a crew would have written it down by T. It is built from the unmasked cohort on the
same windows as every combination and appears as aggregation `triage` under mask `none`, imputation
`none`, gaps `none`. At T=0 it equals `latest`; the distance to the time-aggregated scores at the
same T is what repeated measurement adds.

The aggregation `latest-triage` is the change since that first assessment (the delta EWS): every
arm's `latest` minus the triage score of the same EWS at the same T, the triage scored with the
arm's own gap strategy: a gap strategy fills the vitals not yet recorded by T on both sides alike
(imputation has nothing to fill in a set of first values), so their points cancel instead of
showing up as change. It is null where either side is, and 0 for everyone at T=0. Read it in the
`forward` arm: forward fill (no time limit) makes `latest` the last value of every vital recorded
by T, the triage its first value - the same vitals on both sides, so the difference is not a
side effect of which vitals happen to be missing in the last row. Without imputation `latest` is a
single, often incomplete row, and the difference mixes change with missingness. Stage B builds the
triage for it even under `triage_baseline: false`. The column name uses a hyphen because value
columns are split at `_` (`score_raw_latest-triage_none`).

### Paired contrasts

Overlapping per-arm intervals say nothing about whether two arms differ: every arm scores the same
patients, and resampling each arm on its own drops that covariance. An `evaluation.contrasts` block
makes Stage B compare pre-specified pairs of arms with a paired bootstrap - a multinomial over the
joint table of the two arms (bucket in A, bucket in B, label), which is exactly a patient bootstrap
in which every drawn patient brings both scores. It writes `contrasts.parquet` next to
`metrics.parquet`.

```bash
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/nemsis_full_run.yaml --eval ews_eval/configs/eval/mortality_48h_30min.yaml
uv run python -m ews_eval.make_report --run outputs/runs/nemsis_full_run/pred_util/mortality_48h_30min/<timestamp> --open
```

T_max = 30 is the primary analysis; the configs in
[configs/eval/sensitivity_15min/](configs/eval/sensitivity_15min/) are the sensitivity analysis -
the same endpoints and families at T_max = 15, on the larger `reaching_end` cohort of T = 15:

```bash
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/nemsis_full_run.yaml --eval ews_eval/configs/eval/sensitivity_15min/mortality_48h_15min.yaml
```

A second sensitivity analysis, [configs/eval/sensitivity_5tp/](configs/eval/sensitivity_5tp/)
(NEMSIS and MIMIC-IV-ED), keeps only patients with at least five measured grid slots in
[t0, t0 + T_max] (`evaluation.minimum_observed_slots`). It reuses Stage A's scores, and the
manifest's `flow` gains the step the rule drops:

```bash
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/nemsis_full_run.yaml --eval ews_eval/configs/eval/sensitivity_5tp/mortality_48h_30min_5tp.yaml
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/mimic_ed_full_run.yaml --eval ews_eval/configs/eval/sensitivity_5tp/mimic_mortality_48h_5tp.yaml
```

`make_report` then adds a **Paired contrasts** section to `report.html` - per EWS and metric a
forest of the tests (filled = rejected after Holm, open = not, diamond = secondary metric) and
the tests as a table - and writes the tests as
`summary_contrasts.csv`.

`extras.plotting.make_contrast_comparison` puts the contrasts of several datasets side by side:
one PNG per family with every EWS in it - a forest with one marker per dataset for a family at
a single offset, the difference over T (one panel per EWS) for a family that varies the
offset - plus the drawn rows as CSV in `outputs/comparisons/<run roots>/`. One call covers one
metric (default: the confirmatory one). `--ews MEWS` cuts every per-EWS family to MEWS and
adds it to their file names; `ews_vs_news` stays whole. Each dataset keeps its own tests and
Holm correction; nothing is pooled.

```bash
uv run python -m ews_eval.extras.plotting.make_contrast_comparison outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run
uv run python -m ews_eval.extras.plotting.make_contrast_comparison outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --metric sens_at_fixed_spec
uv run python -m ews_eval.extras.plotting.make_contrast_comparison outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --ews NEWS
```

- **Families** (`diff = arm_a − arm_b`, once per EWS unless a family compares the rulesets) are fixed
  before looking at results, in their own file that every endpoint of one kind of run shares:
  [contrasts/30min.yaml](configs/eval/contrasts/30min.yaml), referenced from
  the eval config as `contrasts: contrasts/30min.yaml`. Stage B copies it into the run
  directory as `contrasts.yaml`. [contrasts/15min.yaml](configs/eval/contrasts/15min.yaml) holds
  the same families at reference T = 15 for the sensitivity configs, and
  [contrasts/mimic.yaml](configs/eval/contrasts/mimic.yaml) the same families at reference T = 360
  for MIMIC-IV-ED's 30-min grid.
- **Only `confirmatory` is tested**: two-sided bootstrap p, Holm-adjusted per family and EWS
  (`p_holm`, `reject`). Every other metric gets the paired difference and its interval
  (`role = secondary`), so `contrasts.parquet` holds all metrics Stage B reports.
- **Every row is a test** at the family's `offset` - set in `fixed`, or varied as its levels
  (a family over offsets, like `over_time`, is how a difference is followed over T).
- **Cohort `reaching_end`, mask `none`, `missing_score: no_alarm`** - the only setting in which both
  arms hold the same patients. Stage B refuses anything else, and an arm the run does not produce,
  before it builds a single window.
- **Checks itself**: every arm's undrawn value must equal its row in `metrics.parquet`.
- `draws` must leave at least 30 draws on the far side of zero at Holm's strictest threshold
  (D · α / 2m ≥ 30); the cost is about a second per pair and offset for discrete scores.

## Slice-based evaluation

`stage_b_slices` asks Stage B's question per group of patients: does a score - and does a repair
strategy - work as well for sparsely measured encounters as for densely measured ones, for the old
as for the young, for women as for men? It reuses Stage B's windows and metrics engine unchanged,
but at **one offset** T (`evaluation.slices.offset`, default 60, `--offset` overrides it).

```bash
uv run python -m ews_eval.stage_b_slices --yaml ews_eval/configs/mcmed_full_run.yaml --eval ews_eval/configs/eval/icu_30min.yaml
uv run python -m ews_eval.stage_b_slices --yaml ews_eval/configs/nemsis_full_run.yaml --eval ews_eval/configs/eval/icu_30min.yaml
uv run python -m ews_eval.make_report --run outputs/runs/mcmed_full_run/slices/icu_30min/<timestamp>
```

The slices are set in the eval config's `evaluation.slices` block (see
[configs/eval/icu_30min.yaml](configs/eval/icu_30min.yaml)) and cut from the **unmasked** cohort once, then
applied unchanged to every arm - within a level the arms hold the same patients and differ only in
the score:

| slice variable | what | levels |
|---|---|---|
| `missing:<vital>` | share of the vital's grid slots in [t0, t0+T] without a value, for every vital the ruleset reads (how rarely the vital was measured); a level is labelled with the number of values it spans | tertiles + `never` |
| `missing_per_occasion:<EWS>` | share of the ruleset's vitals missing per occasion - a slot with at least one of them - averaged over the occasions in [t0, t0+T] (how complete each assessment was) | tertiles + `never` |
| `age` | from the dataset's covariate loader (see its README) | `age_bands` + `unknown` |
| `sex` | as the source records it; NEMSIS has none, so the slice skips itself there | `female`, `male`, any other recorded value under its own spelling, + `unknown` |
| `trajectory_min` | length of the whole cached trajectory | tertiles |

A tie across a quantile edge merges the two bins, and a variable left with one level is skipped. By
default only mask `none` is sliced, with every imputation × gap strategy; `full` is refused - its
missingness is zero by construction.

The report is a forest page - slice levels down, one series per strategy - with four readings: the
metric per level, the level against the whole population, the arm against the unrepaired arm, and
the *interaction*, how much more a repair strategy buys in a level than it does overall.
Unless `evaluation.triage_baseline` is false, the triage baseline is sliced too and drawn as its
own `triage` series, scored with the pinned gap strategy, so every level shows whether repeated
measurement beats a single assessment there. `summary_slice_deltas.csv` lists the largest interactions, `summary_slices.csv` the size and
prevalence of every level.

Four things to know before reading a slice:

- **Missingness is informative, and it can run either way.** On MC-MED ICU the lowest `missing:sbp`
  tertile has 11.3% prevalence and the highest 1.8% - a sick patient gets the cuff cycled. A
  difference between levels is case mix *and* data quality at once, so read the prevalence first.
- **Only prevalence-free metrics are compared** (`auprc_lift`, `pt_max_lift`, `auroc`,
  `net_benefit_std`), and a level below `min_positives` gets none. Only encounters that reach T are
  evaluated: at T=60 that is 89% of MC-MED stays but 9% of NEMSIS missions, hence `--offset 30` there.
- **Level against reference level has an interval; arm against arm does not.**
  `summary_slice_differences.csv` compares every level with its variable's reference level, same
  arm, with a 95% CI. `slices.reference_levels` picks it (e.g. `{age: 65-79, sex: male}` - a
  reference with many positives gives narrower intervals); a variable left out uses its first level
  (female, the youngest age band, the lowest missingness tertile, the shortest trajectories). Two levels are different patients, so their standard errors add in
  quadrature (a normal approximation of the two percentile intervals - exploratory). Against `all`
  that would be wrong, the whole population contains the level. The repair gains and interactions
  (`summary_slice_deltas.csv`) stay point estimates: two arms of one level are the same patients,
  so overlapping intervals are no test of their difference.
- **`sex` is what the source recorded, not ground truth.** `F`/`M` are renamed to `female`/`male` so
  a level means the same across datasets; any other value keeps its own spelling - MC-MED's `U`
  stays `U` and never merges into `unknown`, which means the source recorded nothing.

## Datasets

This repository ships one loader, `parquet`, for your own files ([example_parquet.yaml](configs/example_parquet.yaml),
see below). The loaders behind the paper's results read the source databases on internal storage
and are not part of it; their configs are, as the record of how each run was made. A command below
that names one of these configs documents that run - it needs the private loader to execute. The
results themselves are in the paper's supplementary material.

| config | source |
|---|---|
| [nemsis_full_run.yaml](configs/nemsis_full_run.yaml) | US national EMS registry (NEMSIS 2025) |
| [mcmed_full_run.yaml](configs/mcmed_full_run.yaml) | Stanford ED (MC-MED) |
| [mimic_ed_full_run.yaml](configs/mimic_ed_full_run.yaml) | Beth Israel ED (MIMIC-IV-ED) |
| [mcmed_masking_run.yaml](configs/mcmed_masking_run.yaml) | MC-MED with MCAR masks |

## Using your own dataset

Everything downstream of the loaders (outlier filter, masking, scoring, cache, metrics) works on
any cohort that meets the column contract, so you do not need to touch the code: bring a parquet
file that meets the contract and point a config at it. The contract, in full in the docstring of
[data/contract.py](data/contract.py), which is also what enforces it:

```
long format     one row per (patient_id, clock)
patient_id      any dtype, but the same one as in your labels
clock           Datetime on a regular grid
missing         null, never a sentinel code
vitals          sbp, dbp, hr, o2sat, rr, etco2, glucose, gcs, temp - any numeric dtype
avpu            String: Alert | Voice | Pain | Unresponsive
gcs             the summed total score, 3-15
units           temp °C, glucose mg/dL, sbp/dbp/etco2 mmHg, o2sat %, hr/rr per minute
labels          one row per patient: patient_id, label (integer 0/1)
```

Copy [configs/example_parquet.yaml](configs/example_parquet.yaml) and
[configs/eval/example_parquet_label.yaml](configs/eval/example_parquet_label.yaml), point their
`path`s at your files and map your column names under `columns`, then run them like any other config:

```bash
uv run python -m ews_eval.stage_a_compute  --yaml ews_eval/configs/example_parquet.yaml
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/example_parquet.yaml --eval ews_eval/configs/eval/example_parquet_label.yaml
```

(`tests/test_pipeline.py` runs exactly these two configs on a synthetic cohort.)

- **Units are not checked.** A ruleset's thresholds are fixed, so temperature in °F does not fail,
  it scores wrong. The one tripwire is `dataset.outlier_limits`, which reports how much of each
  vital its bounds swallowed - a vital at "100.0% nulled" is a unit mismatch, not a cohort.
- **`maximum_duration_min`**. The EMS configs cap trajectories at 120 minutes, which would throw
  away every patient of a ward dataset spanning days. Leave it empty unless your trajectories really
  are short; the same goes for `minimum_timepoints` and `minimum_duration_min`.
- **`patient_id` dtype** is never cast - it only has to be the *same* in cohort and labels. Stage B
  refuses to join a Float64 cohort to String labels instead of silently returning zero rows.

`dataset.columns` renames, nothing more. Sentinel codes, units and timestamp formats are yours to
decode before you write the file. Everything after it - gridding, slot
aggregation, the duration and timepoint filters - is `shape_timeseries` in
[data/timeseries.py](data/timeseries.py) and identical for every dataset.

### Adding a dataset package

For a source read from its raw tables rather than from a prepared parquet. [data/parquet/](data/parquet/)
is the template.

1. **`cohort.py`, `labels.py`, `covariates.py`**, each with the signature every package shares:

   ```python
   load_cohort(dataset_cfg)                                         # ends in shape_timeseries(df, **shape_kwargs(dataset_cfg))
   load_label(dataset_cfg, label_cfg, patient_ids=None)             # one row per patient: patient_id, label (Int8)
   load_covariates(dataset_cfg, covariates_cfg=None, patient_ids=None)  # patient_id + age / sex, whatever the source has
   ```

   The contract is checked on every return. Decode the source's vocabulary (sentinel codes, units,
   timestamps) here, log each filter step with `io.log`, and leave out a covariate the source lacks
   rather than guessing it.
2. **Register it**: re-export the functions in `data/<name>/__init__.py` and add one entry to
   `DATASETS` in [data/\_\_init\_\_.py](data/__init__.py). The package name is the `dataset.name` of
   its configs.
3. **Tests**: `tests/data/test_<name>.py` - small hand-written tables with one patient per edge case
   (adult filter, unparseable time, an outcome that cannot be placed).
4. **Configs and docs**: a small config (`limit_patients`) and the full run, eval configs if its
   endpoints differ, and a row in the *Datasets* table above.

No `*_LOGIC_VERSION` bump is needed for a new dataset: its `dataset` block is part of every cache key
already. Bump one only when a change alters what an existing dataset returns.

## Endpoints

Endpoint names are shared across datasets, so one eval config can be pointed at any cohort -
[configs/eval/icu_30min.yaml](configs/eval/icu_30min.yaml) runs on NEMSIS and MC-MED alike. Each
label loader answers a name from its own vocabulary, or raises. Patients with a cardiac arrest
left the cohort on NEMSIS for every endpoint; on a dataset without cardiac-arrest timing (MC-MED,
MIMIC-IV-ED, parquet) `ca_mode: no_ca` has no effect.

The loaders behind the paper's runs derived their labels like this:

| `type` | NEMSIS | MC-MED | MIMIC-IV-ED |
|---|---|---|---|
| `icu` | ICU destination codes vs general-ward codes | `ED_dispo` ICU vs Discharge | ADMITTED and reaching an ICU vs HOME |
| `mortality` | ED death, or hospital death within `window_hours` of ED arrival | `DC_dispo` Expired within `window_hours` | `deathtime` within `window_hours` of `intime` |
| `icd10` | `icd10_code` among the hospital diagnoses | `icd10_code` among `Dx_ICD10` | `icd10_code` among the ICD-10-era `ed/diagnosis.csv` |

Sepsis is `A40`, `A41` and `R65.2` in every sepsis eval config - `R65` as a whole would add R65.1,
SIRS of *non-infectious* origin. A parquet dataset brings its own label column.

### Cardiac-arrest split (`ca_mode`)

On EMS data, cardiac arrest (CA) accounts for most of the 48 h mortality: 59.4% of the deaths in
the NEMSIS 1-min eval cohort, at 61-73% mortality in the CA patients against about 1% otherwise. A
mortality AUROC there largely measures whether a score recognises a patient who is already in
arrest, and the vitals of an arrest are distorted for every endpoint.
`evaluation.label.ca_mode` separates the two:

| `ca_mode` | keeps | config |
|---|---|---|
| `all` (default) | everyone | the MIMIC-IV-ED configs |
| `no_ca` | patients without CA | every shared 1-min config, e.g. [mortality_48h_30min.yaml](configs/eval/mortality_48h_30min.yaml) |
| `ca` | CA patients only | - |

The patients outside the mode leave the cohort; they are not relabelled 0. On NEMSIS, a PCR was
CA if the arrest field said before *or after* EMS arrival, or CPR / mechanical CPR was on the
procedure list, or the primary impression was cardiac arrest. A defibrillation with none of these
is a cardioversion, not CA. An I46 hospital diagnosis alone did not make CA: no source times an
in-hospital arrest, so without EMS evidence the arrest is read as after handover - a deterioration
the score should catch.

- **Prehospital flags only.** MC-MED, MIMIC-IV-ED and parquet datasets time no arrest: there
  `no_ca` keeps every patient (one log line says so), so the same eval config and endpoint name
  serve every 1-min dataset, and `ca` raises. In the ED cohorts CA explains about 10% of the 48 h
  deaths. The comparison figures mark a dataset where the restriction took effect:
  `NEMSIS (EMS, no CA)`, but `MC-MED (ED)`.

## Tests

One pytest suite, laid out like the package. `test_pipeline.py` runs every stage on a synthetic
parquet cohort, so no data is needed:

```bash
uv sync
uv run python -m pytest ews_eval/tests              # everything
uv run python -m pytest ews_eval/tests/data         # parquet loader, contract, gridding
uv run python -m pytest ews_eval/tests/scoring      # every mask type, seeds, dtypes
uv run python -m pytest ews_eval/tests/evaluation   # metrics against sklearn, bootstraps against scipy, windows, slices, contrasts, technical error
uv run python -m pytest ews_eval/tests/report       # the report data layer and the slice contrasts
uv run python -m pytest ews_eval/tests/test_cache.py ews_eval/tests/test_pipeline.py   # cache keys, end to end
```
