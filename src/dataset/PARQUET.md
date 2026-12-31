# Evaluation positions

Run `mise run convert` from the workspace root. The converter reads
`dataset.binpack` from `config/eval.toml` and writes `dataset.parquet`
(default `data/positions/`). It keeps complete sequences up to
`dataset.max_positions` (50 million). Omit the cap to convert the whole file.
The input stays in place.

Every tenth sequence goes to the test split. All other sequences go to training.
The converter assigns the split before partitioning and discards the sequence
ID. Training and benchmarking use `dataset.train_positions` (9 million) and
`dataset.test_positions` (1 million). Override them with `--train-positions`
and `--test-positions`. Both tasks report the test score as validation WDL cross-entropy.

Both tasks accept evaluator paths relative to `weights/` without the `.bin`
extension, or whole folders (`openings`, `middlegame`, `endgame`). With no
arguments they use the full sample. Use `--list` to see available names.
Exact material classes also accept short names such as `KRPPPvKRPPP`.

```sh
mise run train -- --weights results/run-1 --init-from endgame/rooks-6p KRPPPvKRPPP
mise run benchmark -- --weights results/run-1 --fast KRPPPvKRPPP
mise run benchmark -- --weights results/run-1
mise run train -- --from results/run-1 --weights results/run-2 --train-positions 18000000 --test-positions 2000000 KRPPPvKRPPP
```

Training reads starting weights from `weights/` and initializes missing models.
An explicit `--from DIR` requires the input files to exist. With `--init-from NAME`,
training starts each selected target from that single compatible evaluator.
Training writes to `--weights DIR` (default `weights/`) and refuses to replace
existing files. Benchmarking uses `--weights DIR` as an overlay. Missing models
come from `weights/`. Each model needs both its binary and its
[training history](../eval/TRAINING.md#weight-history). An incomplete pair
fails the run. Stockfish builds embed the binaries from `weights/`.

`benchmark --fast` reads only the test split and measures one
latency pass. Use a full run for baseline comparisons and Elo estimates.

```sh
mise run capture-trace
mise run benchmark -- --trace-only
mise run benchmark -- --trace --weights results/run-1
```

Capture replaces the local `data/search.trace` with evaluation calls from ten
Stockfish searches. Reuse that file across experiments. Timed
searches can produce different traces on each capture. Replay measures the Rust
entry point in recorded order and preserves repeated calls. Evaluator selections
filter the trace. `--trace-only` skips Parquet. `--trace` keeps the usual WDL cross-entropy
and uses replay for overall latency. Breakdown rows still time validation positions.
Use `--trace --save-baseline` to replace the single local baseline with a trace run.
Comparisons require the same trace, sample sizes and clipping limit.
Refresh an outdated baseline with `mise run benchmark -- --save-baseline`.

## Storage and sampling

Each block covers 128 consecutive binpack chunks, except the last. For example,
`block=00000/split=train/piece_count=9/positions.parquet` holds nine-piece
training positions from the first block. Positions retain input order within
each partition. Row groups contain 65,536 rows, with a shorter final group
when needed. Adding evaluators requires no data rewrite.

The converter publishes each block atomically. Rerun the same command to
resume after an interruption. It checks the input path, length, modification
time, cap, byte range, sequence offset and Parquet footer row counts.
The final `_files` Parquet table lists the split, piece count, relative path
and row count of each file.

Within each split, the reader allocates the sample proportionally to the number
of rows at each piece count. It takes the first rows in block order at each
count. Polars scans only relevant counts and filters by material when possible.
The router selects exact matches. A targeted run sees the same positions for
its evaluators as a full run. Requested counts must fit the stored splits.
Increasing the sample size changes the sample and can change the trained weights.

| Column | Meaning |
| --- | --- |
| `material` | Queen, rook, bishop and knight counts per side in four hex digits. The larger key comes first. BvN is `0x0010_0001`. |
| `score` | Signed 16-bit Stockfish units from the side to move, before conversion to cp or clipping. |
| `white_to_move` | Boolean. |
| `wp`, `wn`, `wb`, `wr`, `wq`, `wk`, `bp`, `bn`, `bb`, `br`, `bq`, `bk` | Unsigned 64-bit bitboards by color and piece. Bit 0 is a1. |

A typical move changes just one bitboard. Files use Zstd level 1, delta
packing for scores and dictionary encoding for material. Training batches
store a white mask and three bit planes per board. Keep the binpack for
sequence boundaries, moves, castling rights, en passant and game results.

To convert a different binpack in full, pass explicit paths and a fresh
output directory.

```sh
mise run convert -- data/another.binpack data/another
```
