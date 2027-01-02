# Evaluation positions

```sh
mise run convert
mise run convert -- data/another.binpack data/another
```

Conversion reads the entire binpack into a fresh directory. The first command
uses `[dataset]` in [eval.toml](../../config/eval.toml). Keep the binpack
for sequence boundaries, moves, castling rights, en passant and results.

Every tenth sequence goes to the test split. The [converter](../convert/src/main.rs)
drops sequence IDs and writes `piece_count=N/{train,test}.parquet` plus a
`_files` index. See the [writer](../convert/src/shard.rs) and [reader](src/parquet.rs)
for the encoding.

Sample sizes apply to the whole split before evaluator selection. Each piece
count contributes a proportional prefix, so targeting one evaluator gives
it the same examples as a full run.

```sh
mise run train -- --weights results/trial endgame/rook-and-minor
mise run benchmark -- --fast --weights results/trial endgame/rook-and-minor
```

Use `--list` for evaluator names. An exact path selects one evaluator.
Quote family patterns such as `'endgame/rooks/*'` or `'endgame/09-16-*'`
to select descendants.

See [training](../eval/TRAINING.md) and
[baseline comparisons](../benchmark/CALIBRATION.md).
