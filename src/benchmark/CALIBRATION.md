# Estimating Elo

Capture traces from validation roots and the latest completed match. Run
`mise run match` first if needed, or pass `--games path/to/games.pgn` to capture.

```sh
mise run capture-trace
mise run benchmark -- --save-baseline
mise run benchmark -- --weights results/trial
```

Saving replaces the local snapshot in `results/benchmark/`. Only use trusted
snapshots because the benchmark runs the saved executable. Keep the trace,
validation sample size and clipping limit fixed.

Use `--changed` for checkpoints and routing changes observed in validation or
either trace. Selections expand across splits and merges so both builds score
the same positions. Name evaluators for local code edits and run the full
comparison for shared code. `--fast` scores validation WDL only.

Timing uses search calls from stratified validation roots without castling
or en passant rights. Calls from replayed match roots determine the frequency
weights. A route absent from that match sample contributes zero to the latency
estimate. Use `--breakdown` to check coverage.

Predicted Elo combines changes in validation WDL cross-entropy and
[paired latency](src/timing.rs). Adjusted Elo also subtracts
changes in [costs](src/cost.rs), including cumulative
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
