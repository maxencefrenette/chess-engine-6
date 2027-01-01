# Choosing a validation dataset

[Results](../../charts/validation-dataset.svg) · [Measurements](../../charts/validation-dataset.toml)

```sh
mise run experiment-validation-dataset
mise run experiment-validation-dataset -- --resume DIR
mise run chart-validation-dataset
```

The first command runs thousands of games. Set the budget in
[eval.toml](../../config/eval.toml) under `experiments.validation_dataset`
and generation profiles in [datagen.toml](../../config/datagen.toml).
It needs local weights, [Parquet positions](../dataset/PARQUET.md), `curl`
and `xz`. Resume from `results/validation-dataset/run-…` once `plan.toml`
exists. The chart command uses saved measurements alone.

The [experiment](src/experiment.rs) scores the same [model variants](src/models.rs)
on generated and [external samples](src/sources.rs). The [report](src/report.rs)
ranks datasets by how well changes in WDL loss predict Elo changes on held-out
model families. Check the follow-up and fine-tunes separately. Large regressions
can dominate the error and obscure small gains.

Compare both models on the same file and sample size. Use `--breakdown` to
check that the sample covers the evaluators you changed.

```sh
mise run benchmark -- --validation DIR/sets/NAME.parquet
mise run benchmark -- --validation DIR/sets/NAME.parquet --weights results/trial
```
