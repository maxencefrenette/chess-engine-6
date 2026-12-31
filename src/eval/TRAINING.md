# Training smaller activity networks

For a warm start, keep the defaults in `config/train.toml` and use
`mise run train --from weights --weights results/pawns endgame/pawns`.
Both CPU and GPU warm starts preserve the shape of each source model.
Use a fresh output directory for each step.

## Training the 32-channel models from scratch

Train the pawn endings and two rook endings in one pass over the binpack
in `config/eval.toml`. The 18 exact pawn balances and the fallback share
three pretraining groups. The first covers two or three pawns, the second
covers selected balances with four to six pawns, and the third covers
the rest. Each rook ending has its own network. All 21 routes fit their
readouts independently on the default Parquet training split.

The GPU uses `pretraining.cold` for `--cold` and `pretraining.warm` for
`--from` in `config/train.toml`.
The offset counts every sequence before chunk 5280 in this binpack,
including held-out games. Each run reports the offset for the next chunk.

```sh
mise run pretrain --cold --weights results/races \
    --start 5280 --offset 58020181 --chunks 6336 endgame/pawns KRPvKR KRPvKRP
mise run train --distill --from results/races --weights results/compact-races \
    endgame/pawns KRPvKR KRPvKRP
```

Each file records its share of the elapsed training time, including
subsequent distillation and fine-tuning.
CUDA accumulates sparse gradients with floating-point atomics. Runs with
the same seed and stream can produce slightly different weights and scores.

## Compressing the readout

`--distill` fits seven ReLUs and one linear term to the original 16-unit
network's response on the training split. It keeps the feature table fixed
and includes the work in each checkpoint's cumulative training time.
It requires a full readout and will refuse a previously distilled model.

To build the mixed set, start with the 21 full readouts from `results/races`
and the remaining full-size checkpoints in `results/full`. Write the
distilled models first. Fill the rest from the repacked directory without
overwriting any distilled model.

```sh
mise run train --distill --from results/full --weights results/compact \
    openings endgame/rooks endgame/bvn endgame/bvb endgame/nvn endgame/pawns
mise run train --repack --from results/full --weights results/repacked
cp -rn results/repacked/. results/compact/
mise run benchmark --trace --weights results/compact
```

For partial runs the benchmark fills in missing files from `weights/`.
Compression can trade accuracy for speed. Compare the adjusted score
before adopting a model.

## Repacking existing weights

Repacking strips unreachable pawn states, enemy king placements and
contacts between pieces that cannot occur together. Keep the full seeds for
pooled GPU training. Repacking preserves training time and position counts.
This step reads no positions.

```sh
mise run train --repack --from weights --weights results/repacked-local
```
