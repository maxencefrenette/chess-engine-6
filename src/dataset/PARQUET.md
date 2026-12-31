# Evaluation positions

Run `mise run convert` from the workspace root. The converter reads
`dataset.binpack` from `config/eval.toml` and writes `dataset.parquet`
(default `data/positions/`). It keeps complete sequences up to
`dataset.max_positions` (50 million). Omit the cap to convert the whole file.
The input stays in place.

Every tenth sequence goes to the test split. All other sequences go to training.
The converter assigns the split before partitioning and discards the sequence
ID. [GPU pretraining](../eval/TRAINING.md) streams the full training split by default.
CPU fine-tuning and benchmarking use `dataset.train_positions` (9 million) and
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

The only partition key is piece count. For example, `piece_count=9/train.parquet`
and `piece_count=9/test.parquet` hold all nine-piece positions in their original
order within each split. Row groups contain 65,536 rows, with a shorter final
group when needed. Adding evaluators requires no data rewrite.

The converter streams chunks into a temporary directory alongside the output.
It publishes the directory after checking the total row count. Choose an empty
destination and restart the conversion if interrupted. The `_files` Parquet
table lists each split, piece count and row count.

Within each split, the reader allocates the sample proportionally to the number
of rows at each piece count. It takes the first rows in input order at each
count. Polars scans only relevant counts and filters by material when possible.
The router selects exact matches. A targeted run sees the same positions for
its evaluators as a full run. Requested counts must fit the stored splits.
Increasing the sample size changes the sample and can change the trained weights.

| Column | Meaning |
| --- | --- |
| `material` | Queen, rook, bishop and knight counts per side in four hex digits. The larger key comes first. BvN is `0x0010_0001`. |
| `score` | Signed 16-bit Stockfish units from the side to move, before conversion to cp or clipping. |
| `white_to_move` | Boolean. |
| `w_low`, `w_mid`, `w_high`, `b_low`, `b_mid`, `b_high` | Three unsigned 64-bit bit planes per color. Bit 0 is a1. |

For each color, a square's three bits encode empty (0), pawn (1), king (2),
bishop (3), rook (4), queen (5) or knight (6). A quiet pawn, king or rook move
changes just one plane. Files use Zstd level 1, delta
packing for scores and dictionary encoding for material. Training batches
store a white mask and three bit planes per board. Keep the binpack for
sequence boundaries, moves, castling rights, en passant and game results.

To convert a different binpack in full, pass explicit paths and a fresh
output directory.

```sh
mise run convert -- data/another.binpack data/another
```
