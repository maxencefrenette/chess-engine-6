# Training

Use the [full Parquet split](../dataset/PARQUET.md). Start with a new output
directory. Training refuses to overwrite existing files.

```sh
mise run train -- --cold --weights results/new
mise run benchmark -- --weights results/new
```

Assign neural dimensions in [EvaluatorId::network](src/registry.rs). Changing
dimensions requires compatible starting weights or a cold start for that evaluator.
[Named recipes](../../config/train.toml) can override sampling stride and
cold or warm optimizer settings by exact evaluator path. Different shapes and
recipes share a CUDA training pass when stride, start mode and memory allow.

Trees and rook-minor evaluators fit on the CPU. `--train-positions` limits the
input before sampling and routing. CUDA reductions can vary slightly across runs.

To continue training one evaluator from its current weights, run

```sh
mise run train -- --from weights --weights results/trial KRPvKR
mise run benchmark -- --fast --weights results/trial KRPvKR
```

Keep each binary with its TOML history. Time and fitted positions accumulate
across warm starts. Release builds embed the binaries in `weights/`.
Benchmark overlays fall back to `weights/` for missing pairs.
