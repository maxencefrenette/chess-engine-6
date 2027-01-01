# Training

Use the [full Parquet split](../dataset/PARQUET.md). Start with a new output
directory. Training refuses to overwrite existing files.

```sh
mise run train -- --cold --weights results/new
mise run benchmark -- --trace --weights results/new
```

The [recipe](../../config/train.toml) sets the sampling stride for each phase.
CUDA trains each activity model independently with eight hidden units.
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
