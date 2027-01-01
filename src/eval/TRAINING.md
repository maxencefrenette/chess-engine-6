# Training

Start with empty output directories. Each step writes only its selected files
and refuses to overwrite them. Use the [full Parquet split](../dataset/PARQUET.md).
If missing, run `mise run convert -- data/nodes5000pv2_UHO.binpack data/positions`.

```sh
mise run pretrain -- --cold --stride 14 --weights results/full openings middlegame
mise run pretrain -- --cold --stride 24 --weights results/full endgame
mise run train -- --distill --from results/full --weights results/compact --train-positions 9000000 activity
mise run train -- --cold --weights results/compact --train-positions 27000000 trees rook-minor
mise run benchmark -- --trace --weights results/compact
```

GPU training covers the activity models. `--stride N` samples every Nth row per piece count.
`--start` and `--train-positions` bound the input before sampling and routing.
Each run restarts the [optimizer schedule](../../config/train.toml).
CUDA reductions can vary slightly with the same seed.

Distillation fits a smaller readout with fixed features. Warm starts preserve
the model's shape. `--repack` drops unreachable rows without fitting.
Keep each binary with its matching TOML history.

```sh
mise run train -- --from weights --weights results/trial endgame/pawns
mise run benchmark -- --fast --weights results/trial endgame/pawns
```

[Accounting](src/artifact.rs) starts with the cold fit and sums time and
fitted positions over every training step. Each recipient of a pooled model
counts the full group's positions. Release builds embed the binaries in
`weights/`. Benchmark overlays fall back to `weights/` for missing pairs.
