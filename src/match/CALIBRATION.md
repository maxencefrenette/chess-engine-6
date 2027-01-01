# Estimating Elo

Capture a trace once, save a baseline, then rerun the benchmark after each change.

```sh
mise run capture-trace
mise run benchmark -- --trace --save-baseline
mise run benchmark -- --trace --weights results/trial
```

Saving replaces the local snapshot in `results/benchmark/`. Only use trusted
snapshots because the benchmark runs the saved executable. Keep the trace,
sample sizes and clipping limit fixed. Omit `--trace` from both benchmark
commands to time validation positions instead.

Use `--changed` for weight or history changes. Name evaluators explicitly for
local code changes. Run the full comparison for shared code, routing changes
or close calls. `--fast` skips baseline comparison.

Predicted Elo combines changes in validation WDL cross-entropy and
[paired latency](../benchmark/src/timing.rs). Adjusted Elo also subtracts
changes in [costs](../benchmark/src/cost.rs), including cumulative
[training costs](../eval/TRAINING.md). The reported range
covers timing variation alone.

## Recalibrating

[eval.toml](../../config/eval.toml) holds the clocks, slopes and penalties.
Recheck the latency slope when changing hardware or time control.

| Experiment | Play matches | Redraw saved data |
| --- | --- | --- |
| [Validation metric](../../charts/validation-metric.svg) | `mise experiments validation_metric` | `mise experiments chart_validation_metric` |
| [Latency](../../charts/latency.svg) | `mise experiments latency` | `mise experiments chart_latency` |
| [Validation dataset](../experiments/VALIDATION.md) | `mise experiments validation_dataset` | `mise experiments chart_validation_dataset` |

For a standalone estimate, pass candidate minus baseline in nats and ns per evaluation.

```sh
mise run estimate-elo -- -0.01 100
```
