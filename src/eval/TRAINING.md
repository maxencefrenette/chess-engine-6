# Training

Use a fresh output directory for each step. Training refuses to overwrite
weights. Warm starts preserve the source model's shape.

```sh
mise run train -- --from weights --weights results/trial endgame/pawns
mise run benchmark -- --fast --weights results/trial endgame/pawns
```

For a cold GPU run followed by CPU distillation, use

```sh
mise run pretrain -- --cold --weights results/full endgame/pawns KRPvKR KRPvKRP
mise run train -- --distill --from results/full --weights results/compact endgame/pawns KRPvKR KRPvKRP
```

GPU training streams the full [Parquet training split](../dataset/PARQUET.md)
by default. `--start` and `--train-positions` apply before routing. Each run
restarts the [optimizer schedule](../../config/train.toml). CUDA reductions
can vary slightly even with the same seed.

`--distill` fits a smaller readout with fixed features. `--repack` strips
unreachable rows without fitting. Keep the full seeds for pooled training.

## Weight history

Keep each `.bin` with its matching `.toml`. Git tracks the history. Release
builds embed the binaries from `weights/`. Benchmark overlays fall back to
`weights/` only for missing pairs.

[Accounting](src/artifact.rs) accumulates time and fitted positions across
warm starts. Each recipient of a pooled network counts the entire group's
positions. Imported checkpoints have unknown earlier position counts.
Keep the source data to reproduce a fit.
