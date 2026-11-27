# ews-ambitus

_ambitus (Latin: extent; in music, the range between a melody's lowest and highest note)_

Early warning scores (EWS) from [earlywarn](https://github.com/ds-lab/earlywarn) on a prehospital
(NEMSIS) and two emergency-department cohorts (MC-MED, MIMIC-IV-ED): how well they work, what the
vital-sign trajectory adds over the first assessment, and how much the handling of missing vitals
moves the result.

- [ews_eval/README.md](ews_eval/README.md) - the pipeline, its configs and the methods
- [ews_eval/extras/README.md](ews_eval/extras/README.md) - analyses and figures across finished runs

The results are in the paper's supplementary material. The source databases and their loaders are
not part of this repository; the pipeline runs on any cohort you bring as a parquet file (see
*Using your own dataset* in the package README).

```bash
uv sync
uv run python -m pytest ews_eval/tests
uv run python -m ews_eval.stage_a_compute  --yaml ews_eval/configs/example_parquet.yaml
uv run python -m ews_eval.stage_b_evaluate --yaml ews_eval/configs/example_parquet.yaml --eval ews_eval/configs/eval/example_parquet_label.yaml
```
