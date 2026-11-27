# ews-ambitus.extras

Analyses that read finished runs instead of producing them. Nothing here touches the cache
except to read it, and nothing recomputes a metric Stage B already wrote. The pipeline itself
(Stage A, Stage B, `make_report`, `missingness_analysis`) stays in the package root; see the
[main README](../README.md).

Every module takes run roots (`outputs/runs/<config>`) and finds the newest run of each
endpoint under them. With `--out-dir` the files go anywhere; without it they go to
`outputs/comparisons/<run roots>/`.

## Analyses

| Module | What it does |
|---|---|
| `runs` | Shared helpers: find the newest run of an endpoint, name datasets and endpoints. No CLI |
| `make_baseline_range` | Baseline Range: spread of AUPRC, AUPRC lift and AUROC over the missing-data handling configurations, per EWS, aggregation and T (`baseline_range.csv`) |
| `make_range_ci` | Paired-bootstrap 95% intervals and null reference for the NEWS ranges at T_max (`baseline_range_ci.csv`) |
| `missingness_comparison` | The newest missingness runs of several run roots side by side: missingness shift and value shift heatmaps, measured-slot density |
| `distinct_encounters` | Distinct analysed encounters per run root over several endpoints (stdout only) |

`make_range_ci`, `missingness_comparison density` and `distinct_encounters` rebuild per-patient
values from the Stage A cache the run's manifest points to, so they need that cache as well.

```bash
uv run python -m ews_eval.extras.make_baseline_range outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run
uv run python -m ews_eval.extras.missingness_comparison shift outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run
uv run python -m ews_eval.extras.missingness_comparison values outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run
uv run python -m ews_eval.extras.make_range_ci outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu
uv run python -m ews_eval.extras.missingness_comparison density outputs/runs/nemsis_full_run outputs/runs/mimic_ed_full_run
uv run python -m ews_eval.extras.distinct_encounters outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --endpoints mortality_48h_30min icu_30min icd10_sepsis_30min
uv run python -m ews_eval.extras.distinct_encounters outputs/runs/mimic_ed_full_run --endpoints mimic_mortality_48h mimic_icu mimic_icd10_sepsis
```

## Figures (`plotting/`)

| Module | What it draws |
|---|---|
| `make_comparison` | Grouped bars: strategy costs per dataset, or the datasets against each other |
| `make_contrast_comparison` | Every contrast family of one endpoint, datasets side by side (forest or over T), plus the drawn rows as CSV |
| `make_over_time` | One contrast family over T: columns = datasets, lines = endpoints or EWS, absolute or in % of arm b |
| `make_single_arm_plots` | AUPRC / AUROC with CI of every aggregation x handling arm at T_max, one figure per run root and metric (`single_arms.csv`) |
| `make_baseline_range_nested` | The three nested ranges R_h, R_{a,h}, R_{T,a,h} of one EWS per dataset x endpoint, plus the ranges as CSV per metric |
| `make_handling_heatmap` | Relative AUPRC change (or AUROC difference) of each handling against no handling, per dataset x endpoint |
| `make_dumbbell` | One EWS over the trajectory against triage, in AUPRC lift and AUROC |

`style.py` holds the sizes, fonts and Okabe-Ito colours the figures share.

```bash
uv run python -m ews_eval.extras.plotting.make_comparison outputs/runs/mcmed_full_run outputs/runs/nemsis_full_run --metric auprc_lift --offset 30 --endpoints mortality_48h_30min icu_30min icd10_sepsis_30min
uv run python -m ews_eval.extras.plotting.make_contrast_comparison outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run --endpoint mortality_48h_30min
uv run python -m ews_eval.extras.plotting.make_over_time outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu --ews NEWS --series endpoint --scale relative
uv run python -m ews_eval.extras.plotting.make_over_time outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu --ews NEWS MEWS CEWS qSOFA --series ews
uv run python -m ews_eval.extras.plotting.make_single_arm_plots outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu
uv run python -m ews_eval.extras.plotting.make_baseline_range_nested outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu
uv run python -m ews_eval.extras.plotting.make_handling_heatmap outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icd10_sepsis_30min icu_30min mimic_mortality_48h mimic_icd10_sepsis mimic_icu
uv run python -m ews_eval.extras.plotting.make_dumbbell outputs/runs/nemsis_full_run outputs/runs/mcmed_full_run outputs/runs/mimic_ed_full_run --endpoints mortality_48h_30min icu_30min icd10_sepsis_30min mimic_mortality_48h mimic_icu mimic_icd10_sepsis --ews NEWS
```
