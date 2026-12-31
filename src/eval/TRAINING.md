# Training smaller activity networks

For a warm start, keep the defaults in `config/train.toml` and use
`mise run train --from weights --weights results/pawns endgame/pawns`.
Both CPU and GPU warm starts preserve the shape of each source model.
Use a fresh output directory for each step.

## Weight history

Keep each evaluator's `.bin` and `.toml` together when copying weights.
Git tracks the TOML. The release engine embeds only the compressed binary.
Training and benchmarking check the binary against the BLAKE3 hash in
the TOML. A missing or mismatched file fails the load.

Read `[[history]]` entries from oldest to newest. An `imported` entry
preserves the cumulative duration and latest fit statistics available
at migration. Earlier datasets and recipes are unknown. Each later entry
names the evaluator and its input binary hash, including when starting
from another evaluator with `--init-from`. Repacking and ablations add no
training time.

Each fit records the effective hyperparameters, dataset source, selection
and a BLAKE3 fingerprint of the ordered boards, turns, targets and score
scales. For a pooled GPU fit the fingerprint covers the entire group's
stream after shuffling and dropping short batches. `group_positions` counts
those rows, while `training.positions` counts this evaluator's contribution.
The benchmark sums fitted positions across each file’s `fit` steps.
Imported history contributes zero tracked positions because its lifetime count
is unknown. Warm starts inherit tracked positions. Repeated fits count again,
while repacks and ablations add none. Independent fits count `training.positions`.
Each file that receives a pooled network counts the full `group_positions`
because all those samples trained its weights. Other networks in the same GPU
batch receive no charge for those rows. The `elo_per_million_positions`
penalty in `config/eval.toml` applies to the change in this sum.

Keep the source data to reproduce a fit. The fingerprint lets you check
whether a later run used the same examples.

## Training the 32-channel models from scratch

Train the pawn endings and two rook endings in one pass over the Parquet training split
in `config/eval.toml`. The 18 exact pawn balances and the fallback share
three pretraining groups. The first covers two or three pawns, the second
covers selected balances with four to six pawns, and the third covers
the rest. Each rook ending has its own network. All 21 routes fit their
readouts independently on the default Parquet training split.

The GPU uses `pretraining.cold` for `--cold` and `pretraining.warm` for
`--from` in `config/train.toml`.
By default GPU training reads the entire training split. Use `--start N`
to skip N positions and `--train-positions M` to take M positions after that.
Both counts apply before evaluator selection. The reader divides each range
proportionally among piece counts and skips unrelated files. For example,
after a run with `--start 0 --train-positions 100000000`, the next range starts
at `--start 100000000`. Each invocation starts its own optimizer schedule.
The training stream mixes piece counts in windows of about four million
positions before routing and shuffling within each group.

```sh
mise run pretrain --cold --weights results/races \
    endgame/pawns KRPvKR KRPvKRP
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
